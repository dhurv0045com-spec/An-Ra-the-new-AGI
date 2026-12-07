"""Verify read-only historical inputs and reconcile their pending jobs."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from experiments.avendi_y8.donors import ARCHIVE_PINS, Y7_FULL
from experiments.avendi_y8.campaign import registry, write

Y8_FULL = "AVENDI_Y8_FULL.zip"
Y8_SHA = "49a33ecb6c50d69a7d6599dcd98cb0de8914636eebad80e6217d6cd4953dabdc"
Y8_SOURCE = "8fcfd9c3788a4ea6398c7e666ff69bf0ff3579fd"


def find_input(directory, name):
    matches = list(directory.glob(name)) if (directory / Y8_FULL).exists() else list(directory.rglob(name))
    if len(matches)>1:
        raise ValueError(f"multiple inputs named {name}")
    return matches[0] if matches else None


def audit(inputs):
    identities = {}
    for name in (Y8_FULL,Y7_FULL,"AVENDI_Y4_FULL.zip","AVENDI_Y6_FULL.zip"):
        path = find_input(inputs,name)
        if path is None:
            identities[name] = None
            continue
        with path.open('rb') as f:
            digest = hashlib.file_digest(f,'sha256').hexdigest()
        if digest != (Y8_SHA if name==Y8_FULL else ARCHIVE_PINS[name]):
            raise ValueError(f"wrong archive digest: {name}")
        identities[name] = {'sha256':digest,'bytes':path.stat().st_size}
    if identities[Y8_FULL] is None:
        raise ValueError('missing historical Y8 FULL')
    with zipfile.ZipFile(find_input(inputs,Y8_FULL)) as z:
        campaign = json.loads(z.read('CAMPAIGN.json'))
        if campaign['source'] != Y8_SOURCE or len(campaign['pending'])!=63:
            raise ValueError('unexpected historical cohort')
        ledger = registry()
        pending = {}
        for job_id in campaign['pending']:
            job = ledger[job_id]
            donor = job.get('optional_archive',Y7_FULL)
            pending[job_id] = {'donor':donor,'input_present':bool(identities[donor]),
                               'previous_reason':campaign['reasons'].get(job_id)}
        return {'archives':identities,'source':Y8_SOURCE,'protocol':campaign['protocol'],
                'historical_completed':len(campaign['completed']),'pending':pending,
                'note':'Input availability only. Historical stage gates and parent parity still apply.'}


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('inputs',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    write(args.output,audit(args.inputs))
