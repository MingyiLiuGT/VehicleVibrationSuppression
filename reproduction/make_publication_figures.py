"""Regenerate the manuscript's eight figures from the published inputs."""
from pathlib import Path
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bootstrap
sys.path.insert(0, str(ROOT/'revision3/robustness'))
import make_figures as current
import analyze_results as baseline
from validate_road_halfcar import figures as halfcar_figures


def main():
    # Figure 1 is the author-edited vector asset; preserve its final artwork.
    baseline.figure_sweeps(json.loads((ROOT/'results/summary.json').read_text()),
                           baseline.read('sweeps.csv'))
    current.fitting()
    current.previous.bump()
    current.measured()
    current.load()
    halfcar_figures()
    # Match the delivered numbering, rather than retained experiment figure IDs.
    sources = {2:ROOT/'results/figures/fig2_sweeps',
               3:current.FIG/'figure3', 4:current.FIG/'figure5',
               5:current.FIG/'figure6', 6:current.FIG/'figure7',
               8:ROOT/'results/road_halfcar/half_measured_road'}
    dest = ROOT/'publication/figures'
    dest.mkdir(parents=True, exist_ok=True)
    for number, source in sources.items():
        for suffix in ['.png', '.pdf', '.svg']:
            shutil.copy2(source.with_suffix(suffix), dest/f'figure{number}{suffix}')
    assert (dest/'figure7.png').is_file(), 'Retain the original half-car schematic.'
    print('Manuscript figures:', dest)


if __name__ == '__main__':
    main()
