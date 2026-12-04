from modules.base import DTMFModule
import i18n
from datetime import datetime


class BandConditionsModule(DTMFModule):
    name = "Band Conditions"
    version = "1.0.0"
    description = "Fetches and speaks current HF/VHF band conditions"
    enabled = True

    dtmf_command = '3'
    requires_rate_limit = True

    def handle_command(self):
        flag_name = self.repeater.module_manager._create_flag_name(self.name)
        self.repeater.module_manager.set_flag(flag_name)

    def execute(self):
        try:
            import requests
            import xml.etree.ElementTree as ET

            response = requests.get("https://www.hamqsl.com/solarxml.php")
            if response.status_code == 200:
                root = ET.fromstring(response.content)
                data = root.find("solardata")

                # Basic space weather
                sfi = data.findtext("solarflux", default="N/A").strip()
                kindex = data.findtext("kindex", default="N/A").strip()
                sunspots = data.findtext("sunspots", default="N/A").strip()
                xray = data.findtext("xray", default="N/A").strip()
                noise = data.findtext("signalnoise", default="N/A").strip()

                current_hour = datetime.now().hour
                is_night = current_hour >= 21 or current_hour < 6
                time_label = "night" if is_night else "day"

                # HF conditions
                bands = data.find("calculatedconditions")
                band_reports = {}
                for band in bands.findall("band"):
                    if band.attrib.get("time") == time_label:
                        band_reports[band.attrib["name"]] = band.text.strip()

                # Build the spoken report (text comes from the locale files)
                bands_text = i18n.table("band_conditions.bands")
                conditions_text = i18n.table("band_conditions.conditions")

                band_phrases = []
                for key, condition in band_reports.items():
                    band_name = bands_text.get(key, key)
                    condition_name = conditions_text.get(condition, condition)
                    band_phrases.append(self.t("band_conditions.band_item", band=band_name, condition=condition_name))
                band_phrase = ". ".join(band_phrases)

                time_phrase = self.t("band_conditions.night" if is_night else "band_conditions.day")

                # VHF phenomena
                vhf_section = data.find("calculatedvhfconditions")
                vhf_phrases = []
                if vhf_section is not None:
                    phenomena_text = i18n.table("band_conditions.phenomena")
                    locations_text = i18n.table("band_conditions.locations")
                    for phenomenon in vhf_section.findall("phenomenon"):
                        status = (phenomenon.text or "").strip()
                        if status.lower() == "band closed":
                            continue  # skip inactive phenomena
                        else:
                            status = self.t("band_conditions.band_open")

                        name = phenomenon.attrib.get("name", "")
                        location = phenomenon.attrib.get("location", "")
                        vhf_phrases.append(self.t(
                            "band_conditions.vhf_item",
                            name=phenomena_text.get(name, name),
                            location=locations_text.get(location, location),
                            status=status
                        ))

                # Build the full spoken report
                full_report = self.t(
                    "band_conditions.report",
                    sfi=sfi, kindex=kindex, sunspots=sunspots, xray=xray,
                    noise=noise, time_phrase=time_phrase, band_phrase=band_phrase
                )

                if vhf_phrases:
                    vhf_report = self.t("band_conditions.vhf_report", phenomena=". ".join(vhf_phrases))
                    full_report += " " + vhf_report

                self.logger.info(f"Speaking band conditions: {full_report}")
                self.repeater.speak_with_piper(full_report)
            else:
                self.logger.warning("Failed to fetch band condition XML data")
        except Exception as e:
            self.logger.error(f"Error during band conditions playback: {e}")

    def can_execute(self):
        if self.repeater.ai_mode_running:
            return False
        return True
