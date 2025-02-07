import sys 
sys.path.append("./open_biomed/easyeditor")

from trainer import MEND
# from trainer import MENDR
from trainer import SERAC, SERAC_MULTI, GRACE


ALG_TRAIN_DICT = {
    'MEND': MEND,
    'SERAC': SERAC,
    'SERAC_MULTI': SERAC_MULTI,
    "GRACE": GRACE
    # 'MOLEDIT': 
    # 'MENDR': MENDR
}