"""Small integration test; diagnostic only, not a research experiment."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import numpy as np
import torch
from nfl import training, experiments, dataset, ablation
from run import figure_writer


def records(week):
    rng = np.random.default_rng(week)
    result = []
    for game in range(2):
        for player in range(2):
            result.append(dict(history=rng.normal(size=(4,10)).astype('float32'),
                static=np.array([.2,.3,.06,1,0],dtype='float32'),
                velocity=np.array([.1,.2],dtype='float32'),
                target=np.array([[.1,.2],[.2,.4],[.3,.6]],dtype='float32'),
                target_mask=np.ones(3,dtype=bool),horizon=3,week=week,
                game_id=week*100+game,play_id=1,nfl_id=player,
                role='Targeted Receiver' if player==0 else 'Defensive Coverage',
                release=np.zeros(2,dtype='float32')))
    return result


def main():
    torch.set_num_threads(1)
    training.MAX_EPOCHS = ablation.MAX_EPOCHS = 1
    experiments.HID_DIM = 8
    dataset.BATCH_SIZE = ablation.BATCH_SIZE = 4
    splits = tuple(records(w) for w in (1,13,16))
    masked = ablation.without_ball(splits[0])
    assert all(np.array_equal(r['static'][:2],np.zeros(2)) for r in masked)
    assert all(np.array_equal(a['static'][2:],b['static'][2:]) and np.array_equal(a['target'],b['target']) for a,b in zip(splits[0],masked))
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        for mode in ('pair','checkpoint'):
            out=root/mode
            ckpt=root/'pair'/'gru_with_ball_best.pt' if mode=='checkpoint' else None
            metrics, intervals=ablation.run_ablation(*splits,out,figure_writer(out),baseline_checkpoint=ckpt)
            assert len(metrics)==4 and len(intervals)==2
            assert all((out/f'{name}.png').is_file() and (out/f'{name}.svg').is_file() for name in ['ball_landing_ablation','ball_landing_bootstrap','ball_landing_horizon','ball_landing_role'])
            if ckpt is not None:
                assert not (out/'gru_with_ball_best.pt').exists()
    print('PASS: matched ablation, checkpoint reuse, paired bootstrap, all four figures.')

if __name__=='__main__':
    main()
