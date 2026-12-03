# Vendored from ORA, https://github.com/zilinjing/femr_chao_meds_v3 @ 5adf7c6428a61538ff498075954165b8de978b3c,
# file src/ora/pat_utils.py. ORA is a fork of FEMR, https://github.com/som-shahlab/femr.
# Copyright the ORA and FEMR authors. Licensed under the Apache License, Version 2.0 (LICENSES/Apache-2.0.txt);
# this file is not covered by this package's MIT license. See NOTICE.
# Modifications in meds-algorithm-motor:
# - imports rewritten from `ora.` to `motor._ora.`

import datetime

import meds
import meds_reader


def get_subject_birthdate(subject: meds_reader.Subject) -> datetime.datetime:
    for e in subject.events:
        if e.code == meds.birth_code:
            return e.time
    raise ValueError("Couldn't find subject birthdate -- Subject has no events " + str(subject.events[:5]))
