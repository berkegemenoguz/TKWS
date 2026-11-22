#!/usr/bin/env python3
"""Fetch only the assigned Speech Commands v0.02 training noise recordings."""
import argparse,hashlib,io,json,tarfile,urllib.request
from pathlib import Path

URL='https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz'
EXPECTED={'doing_the_dishes.wav','dude_miaowing.wav','exercise_bike.wav','pink_noise.wav','running_tap.wav','white_noise.wav'}


class LimitedReader:
    def __init__(self,stream,limit):self.stream=stream;self.limit=limit;self.count=0
    def read(self,size=-1):
        size=min(1024*1024 if size<0 else size,self.limit-self.count)
        if size<=0:raise RuntimeError('Noise was not reached within the download cap; no full corpus was downloaded.')
        data=self.stream.read(size);self.count+=len(data);return data


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',default='.local/noise');args=p.parse_args()
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True);hashes={};downloaded=0
    request=urllib.request.Request(URL,headers={})
    with urllib.request.urlopen(request,timeout=60)as response:
        reader=LimitedReader(response,3*1024*1024*1024)
        with tarfile.open(fileobj=reader,mode='r|gz')as archive:
            for member in archive:
                parts=Path(member.name).parts
                if not member.isfile():continue
                if Path(member.name).name == 'LICENSE':
                    (root/'DATASET_LICENSE.txt').write_bytes(archive.extractfile(member).read())
                    continue
                if '_background_noise_'not in parts:continue
                name=Path(member.name).name
                if name not in EXPECTED and name!='README.md':continue
                data=archive.extractfile(member).read()
                if len(data)>10*1024*1024:raise RuntimeError('Unexpected noise member size.')
                (root/name).write_bytes(data)
                if name in EXPECTED:hashes[name]=hashlib.sha256(data).hexdigest()
                if set(hashes)==EXPECTED:
                    print(f'Read {reader.count} archive bytes and found all six noise recordings.',flush=True)
                    break
        downloaded=reader.count
    if set(hashes)!=EXPECTED:raise RuntimeError('Incomplete noise download; do not use it for v1.')
    (root/'source.json').write_text(json.dumps({'source':'speech_commands_v0.02_training_background_noise',
        'license':'CC BY 4.0','origin':URL,'archive_members':'_background_noise_ only; no test archive',
        'sha256':hashes,'network_bytes_read':downloaded},indent=2)+'\n')
    print(f'Fetched {len(hashes)} training noise recordings; read {downloaded} archive bytes; no other audio extracted.')


if __name__=='__main__':main()
