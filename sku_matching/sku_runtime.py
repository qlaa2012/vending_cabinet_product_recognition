"""SKU evaluation uses the same inference implementation as the standalone pipeline."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
sys.path.insert(0, str(RUNTIME))

from perception.sku import SKUEncoder, encode_rois


def load_encoder(assets, lora, device):
    encoder = SKUEncoder({**assets, "lora": lora}, device)
    return encoder.model, encoder.matcher
