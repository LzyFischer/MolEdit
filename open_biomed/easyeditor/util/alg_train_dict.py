import sys 
sys.path.append("./open_biomed/easyeditor")

from trainer import MEND
# from trainer import MENDR
from trainer import SERAC, SERAC_MULTI


ALG_TRAIN_DICT = {
    'MEND': MEND,
    'SERAC': SERAC,
    'SERAC_MULTI': SERAC_MULTI,
    # 'MOLEDIT': 
    # 'MENDR': MENDR
}