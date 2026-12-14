"""All default paths are derived from this unpacked Battery directory."""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = PACKAGE_ROOT.parent
DATASET_ROOT = PACKAGE_ROOT / "data"
TRAIN_DATA_DIR = DATASET_ROOT / "train"
VAL_DATA_DIR = DATASET_ROOT / "val"
TEST_DATA_DIR = DATASET_ROOT / "test"
OUTPUT_ROOT = PACKAGE_ROOT / "outputs"

FEATURE_COLUMNS = [
    "PackCurrent", "PackVoltage", "PackT", "PackSOC", "PackInlet",
    "PackOutlet", "PumpFlow", "VehicleSpeed", "Tamb",
]
PARAMETER_COLUMNS = ["Rom", "Rp", "Cp", "ocv_bias", "h", "hca", "Rc"]
RAW_COLUMN_MAPPING = {
    "SubCANR_HvBattActCur": "PackCurrent",
    "TmRteIn_HvBattActPackU": "PackVoltage",
    "sTmSigIn_Te_HvBattCellTMax": "PackTmax",
    "sTmSigIn_Te_HvBattCellTMin": "PackTmin",
    "TmRteOut_HvBattInletCooltT": "PackInlet",
    "TmRteOut_HvBattOutletCooltT": "PackOutlet",
    "hvbattcellmaxsoc": "PackSOCmax",
    "hvbattcellminsoc": "PackSOCmin",
    "Pump_Heat_ActFlow": "PumpFlow",
    "COMM_VehicleSpd": "VehicleSpeed",
    "TmRteOut_AmbTEstimd": "Tamb",
}
# Preserve the original training objective. SOC error is reported, not optimized.
LOSS_WEIGHTS = {"loss_voltage": 0.1, "loss_temperature": 2.0, "loss_outlet": 3.0}


def bundle_path(path):
    """Use portable paths in logs for files within this bundle."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(BUNDLE_ROOT).as_posix()
    except ValueError:
        return str(resolved)
