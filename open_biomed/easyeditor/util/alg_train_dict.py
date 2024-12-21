import sys 
sys.path.append("/project/uvadm/zhenyu/project/OpenBioMed/open_biomed/easyeditor")

from trainer import MEND
from trainer import MENDR
from trainer import SERAC, SERAC_MULTI
from trainer import MALMEN


ALG_TRAIN_DICT = {
    'MEND': MEND,
    'SERAC': SERAC,
    'SERAC_MULTI': SERAC_MULTI,
    'MALMEN': MALMEN,
    'MENDR': MENDR
}