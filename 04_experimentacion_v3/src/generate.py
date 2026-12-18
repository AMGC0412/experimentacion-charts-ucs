"""Generate an SSC chart using the deployment checkpoints only."""
from pathlib import Path
import argparse

import numpy as np
import torch

from common import ROOT, read, write, sha
from networks import PlacementNet, SelectorNet
from hybrid import HybridPlacementNet
from inference import placement_probabilities, select_steps, pick_peaks
from export_ssc import ssc_text, verify_export
from metrics_v2 import contact_violations


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--song-id')
    source.add_argument('--source-json', type=Path)
    parser.add_argument('--condition', choices=['audio', 'multimodal'], default='audio')
    parser.add_argument('--decoder', choices=['auto', 'joint_map', 'expected_set_f1'], default='auto')
    parser.add_argument('--meter', type=int, required=True)
    difficulty_group = parser.add_mutually_exclusive_group()
    difficulty_group.add_argument('--difficulty')
    difficulty_group.add_argument('--difficulties', nargs='+',
                                  choices=['Beginner', 'Easy', 'Medium', 'Hard', 'Challenge', 'Edit'])
    parser.add_argument('--song-type', default='UNKNOWN')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/generated.ssc')
    args = parser.parse_args()
    difficulties = args.difficulties or [args.difficulty or 'Hard']
    if not difficulties or len(difficulties) != len(set(difficulties)):
        raise ValueError('Provide one or more unique difficulty names')

    if not 1 <= args.meter <= 23:
        raise ValueError('Meter must be an integer from 1 to 23')
    if not ROOT.is_dir():
        raise FileNotFoundError(f'Project root not found: {ROOT}')

    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    deployment = read(ROOT / 'results/refit_runs.json')
    condition = args.condition

    if args.song_id:
        songs = read(ROOT / 'data/manifest.json')['songs']
        song = next((item for item in songs if item['song_id'] == args.song_id), None)
        if song is None:
            raise ValueError(f'Song ID is not in the manifest: {args.song_id}')
    else:
        song = read(args.source_json)
        if condition != 'audio' and not song.get('pose_available'):
            raise ValueError('A multimodal request requires actual pose inputs')

    feature_path = Path(song['feature_path'])
    if not feature_path.is_absolute():
        feature_path = ROOT / feature_path
    if not feature_path.is_file():
        raise FileNotFoundError(f'Feature archive not found: {feature_path}')
    if sha(feature_path) != song['feature_sha256']:
        raise ValueError(f'Feature archive hash mismatch: {feature_path}')
    with np.load(feature_path, allow_pickle=False) as archive:
        features_for_song = {
            key: archive[key].astype('float32' if key in ['times', 'beats', 'rhythm'] else 'float16')
            for key in archive.files
        }

    ensembles = {}
    for stage in ['placement', 'selector']:
        models = []
        for record in deployment['runs']:
            if record['condition'] != condition or record['stage'] != stage:
                continue
            checkpoint = ROOT / record['checkpoint']
            if not record.get('complete') or not checkpoint.is_file():
                raise FileNotFoundError(f'Incomplete or missing deployment checkpoint: {checkpoint}')
            if sha(checkpoint) != record['checkpoint_hash']:
                raise ValueError(f'Deployment checkpoint hash mismatch: {checkpoint}')

            state = torch.load(checkpoint, map_location=device, weights_only=False)
            if stage == 'placement':
                model_class = HybridPlacementNet if deployment['architecture'] == 'hybrid_local_beat_tcn' else PlacementNet
            else:
                model_class = SelectorNet
            model = model_class(condition).to(device).eval()
            model.load_state_dict(state['state'])
            models.append((model, state['stats'], record['checkpoint_hash']))

        if len(models) != 3:
            raise RuntimeError(
                f'Expected 3 deployment models for {condition}/{stage}; found {len(models)}'
            )
        ensembles[stage] = models

    song_id = song['song_id']
    rows = [{
        'song_id': song_id,
        'chart_id': song_id + '_REQUESTED' if len(difficulties) == 1 else
                    song_id + '_REQUESTED_' + str(index + 1) + '_' + difficulty.upper(),
        'meter': args.meter,
        'difficulty': difficulty,
        'song_type': args.song_type,
    } for index, difficulty in enumerate(difficulties)]
    features = {song_id: features_for_song}
    calibration = dict(deployment['calibration'][condition])
    if args.decoder != 'auto':
        calibration['decoder'] = args.decoder

    probabilities = placement_probabilities(
        {song_id: song}, features, rows, ensembles['placement'],
        'deployment', condition, device=device,
    )
    peaks = {
        row['chart_id']: pick_peaks(
            probabilities[row['chart_id']],
            features_for_song['times'],
            calibration['threshold'],
        )
        for row in rows
    }
    predictions = select_steps(
        features, rows, peaks, ensembles['selector'], calibration['hold_threshold'],
        probabilities=probabilities, decoder=calibration['decoder'], device=device,
    )
    for row in rows:
        violations = contact_violations(predictions[row['chart_id']])
        if violations:
            raise RuntimeError(f"{row['difficulty']} chart contains {violations} contact violations")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        ssc_text(song, rows, predictions, features_for_song, condition + '_deployment'),
        encoding='utf8',
    )
    roundtrip = verify_export(args.output, song_id, rows, predictions)
    write(args.output.with_suffix('.json'), {
        'scope': 'Deployment refit; this generation is not an external-test result',
        'source': song,
        'requested': rows[0] if len(rows) == 1 else rows,
        'calibration': calibration,
        'roundtrip': roundtrip,
        'events': predictions[rows[0]['chart_id']] if len(rows) == 1 else predictions,
        'ssc_sha256': sha(args.output),
    })
    print(args.output)
    print(roundtrip)


if __name__ == '__main__':
    main()
