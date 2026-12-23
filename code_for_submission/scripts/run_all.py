"""命令行入口。可运行全部实验或指定一组。"""
import argparse
import logging
from pathlib import Path

import color
import grayscale
import hybrid
from domino_core import ROOT


def main():
    jobs = {'grayscale': grayscale.main, 'hybrid': hybrid.main, 'color': color.main}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=['all', *jobs], nargs='?', default='all')
    parser.add_argument('--output', type=Path, default=ROOT/'reproduced', help='结果输出目录')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    for name, run in jobs.items():
        if args.experiment in ('all', name):
            dest = args.output/name
            logging.info('Start %s -> %s', name, dest)
            run(dest)
            logging.info('Finished %s', name)


if __name__ == '__main__':
    main()
