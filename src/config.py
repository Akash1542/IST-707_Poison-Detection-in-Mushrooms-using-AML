from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / 'data' / 'agaricus-lepiota.data'
ARTIFACT_DIR = Path(os.environ.get('ARTIFACT_DIR', ROOT / 'artifacts'))
FEATURES = [
    'cap_shape', 'cap_surface', 'cap_color', 'bruises', 'odor',
    'gill_attachment', 'gill_spacing', 'gill_size', 'gill_color',
    'stalk_shape', 'stalk_root', 'stalk_surface_above_ring',
    'stalk_surface_below_ring', 'stalk_color_above_ring',
    'stalk_color_below_ring', 'veil_type', 'veil_color', 'ring_number',
    'ring_type', 'spore_print_color', 'population', 'habitat',
]
WARNING = ('Educational benchmark only. Never use this model to determine '
           'whether a real mushroom is safe to eat.')
