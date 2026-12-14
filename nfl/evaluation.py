import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from IPython.display import display
from .config import DEVICE, SEED, FPS, PLAYER_KEYS, FRAME_KEYS, GAME_KEYS
from .training import predict_batch

MODEL_SPECS = [('Constant Velocity','cv'), ('Single-Player GRU','gru'),
               ('GRU + Attention','attention'), ('Transformer','transformer')]

@torch.no_grad()
def score_models(model, loader):

    model.eval()
    chunks = []

    for batch in loader:

        pred = model(
            batch["history"].to(DEVICE),
            batch["history_lengths"],
            batch["static"].to(DEVICE),
            batch["velocity"].to(DEVICE),
            batch["horizon"]
        ).cpu().numpy()

        truth = batch["target"].numpy()
        mask = batch["mask"].numpy().astype(bool)
        velocity = batch["velocity"].numpy()

        for i, info in enumerate(batch["metadata"]):

            valid_idx = np.flatnonzero(mask[i])

            if len(valid_idx) == 0:
                continue

            steps = valid_idx + 1

            # Constant-velocity predictions
            cv = velocity[i][None, :] * steps[:, None]

            chunks.append(pd.DataFrame({
                **info,
                "frame_id": steps,
                "actual_x": truth[i, valid_idx, 0],
                "actual_y": truth[i, valid_idx, 1],
                "gru_x": pred[i, valid_idx, 0],
                "gru_y": pred[i, valid_idx, 1],
                "cv_x": cv[:, 0],
                "cv_y": cv[:, 1]
            }))

    return pd.concat(chunks, ignore_index=True)

def score_summary(frames, prefix):

    dx = frames[f"{prefix}_x"] - frames["actual_x"]
    dy = frames[f"{prefix}_y"] - frames["actual_y"]

    squared_xy = dx**2 + dy**2
    distance = np.sqrt(squared_xy)

    # FDE uses the final valid frame for each trajectory
    final_idx = frames.groupby(
        PLAYER_KEYS, sort=False
    )["frame_id"].idxmax()

    return {
        "RMSE": np.sqrt(squared_xy.sum() / (2 * len(frames))),
        "ADE": distance.mean(),
        "FDE": distance.loc[final_idx].mean(),
        "Frames": len(frames),
        "Trajectories": len(final_idx)
    }

@torch.no_grad()
def score_all_models(loader, gru_model, attention_model, transformer_model):
    nets = {'gru': gru_model, 'attention': attention_model, 'transformer': transformer_model}
    for net in nets.values():
        net.eval()
    chunks = []
    for batch in loader:
        preds = {p: predict_batch(net, batch, p != 'gru').cpu().numpy()
                 for p, net in nets.items()}
        truth = batch['target'].numpy()
        mask = batch['mask'].numpy()
        vel = batch['velocity'].numpy()
        for i, info in enumerate(batch['metadata']):
            ix = np.flatnonzero(mask[i])
            if not len(ix):
                continue
            steps = ix+1
            data = {**info, 'frame_id':steps, 'actual_x':truth[i,ix,0], 'actual_y':truth[i,ix,1],
                    'cv_x':vel[i,0]*steps, 'cv_y':vel[i,1]*steps}
            for prefix, pred in preds.items():
                data[f'{prefix}_x'] = pred[i,ix,0]
                data[f'{prefix}_y'] = pred[i,ix,1]
            chunks.append(pd.DataFrame(data))
    frames = pd.concat(chunks, ignore_index=True)
    assert not frames.duplicated(FRAME_KEYS).any()
    return frames

def model_comparison(frames):
    results = pd.DataFrame([{'Model':name, **score_summary(frames, p)} for name,p in MODEL_SPECS])
    base = results.loc[results.Model.eq('Single-Player GRU'),'RMSE'].iloc[0]
    results['RMSE reduction vs GRU (%)'] = 100*(base-results.RMSE)/base
    return results

def paired_game_bootstrap(frames, candidate, reference, n_boot=2000, seed=SEED):
    temp = frames[GAME_KEYS].copy()
    for p in [candidate, reference]:
        temp[p] = (frames[f'{p}_x']-frames.actual_x)**2 + (frames[f'{p}_y']-frames.actual_y)**2
    temp['n'] = 1
    totals = temp.groupby(GAME_KEYS)[['n',candidate,reference]].sum().to_numpy(dtype=float)
    if len(totals) < 2:
        raise ValueError('At least two test games are needed for paired bootstrap.')
    n,c,r = totals.sum(axis=0)
    cand_rmse, ref_rmse = np.sqrt(c/(2*n)),np.sqrt(r/(2*n))
    rng_boot = np.random.default_rng(seed)
    samples = totals[rng_boot.integers(0,len(totals),size=(n_boot,len(totals)))].sum(axis=1)
    delta = np.sqrt(samples[:,1]/(2*samples[:,0])) - np.sqrt(samples[:,2]/(2*samples[:,0]))
    lo,hi = np.quantile(delta,[.025,.975])
    return {'Candidate RMSE':cand_rmse,'Reference RMSE':ref_rmse,
            'Delta RMSE':cand_rmse-ref_rmse,'Reduction (%)':100*(ref_rmse-cand_rmse)/ref_rmse,
            'CI lower':lo,'CI upper':hi,'Games':len(totals)}

def interpret(row):
    if row['CI upper'] < 0:
        return 'supports improvement'
    if row['CI lower'] > 0:
        return 'supports higher error (worse performance)'
    return 'inconclusive (the interval includes zero)'

def evaluate_models(gru_model, attention_model, transformer_model, context_val_loader, context_test_loader, test_records, receiver_separation, FIG_DIR, save_figure):
    SAVE_FIGURES = True
    all_val_predictions = score_all_models(context_val_loader, gru_model, attention_model, transformer_model)
    validation_comparison = model_comparison(all_val_predictions)
    print('Validation weeks 13–15 (model selection)')
    display(validation_comparison.round(4))

    test_predictions = score_all_models(context_test_loader, gru_model, attention_model, transformer_model)
    test_comparison = model_comparison(test_predictions)
    print('Held-out test weeks 16–18 (research questions)')
    display(test_comparison.round(4))
    assert test_predictions[PLAYER_KEYS].drop_duplicates().shape[0] == len(test_records)

    # Role-level results, long-horizon errors and coverage-distance diagnostics.
    role_test = pd.concat([model_comparison(g).assign(Role=role)
                           for role,g in test_predictions.groupby('role')], ignore_index=True)
    display(role_test[['Role','Model','RMSE','ADE','FDE','Frames','Trajectories']].round(4))

    horizon_test = pd.DataFrame([
        {'Frame':step, 'Seconds':step/FPS, 'Model':name, 'Frames':len(g),
         'RMSE':np.sqrt(((g[f'{p}_x']-g.actual_x)**2 + (g[f'{p}_y']-g.actual_y)**2).mean()/2)}
        for step,g in test_predictions.groupby('frame_id') for name,p in MODEL_SPECS])

    receiver_test = test_predictions.loc[test_predictions.role.eq('Targeted Receiver')].merge(
        receiver_separation[PLAYER_KEYS+['nearest_defender_yards']], on=PLAYER_KEYS, how='left',
        validate='many_to_one')
    receiver_test['Separation'] = pd.cut(receiver_test.nearest_defender_yards,
                                         bins=[0,2,5,np.inf], labels=['0–2 yd','2–5 yd','5+ yd'],
                                         include_lowest=True)
    coverage_groups = [model_comparison(g).assign(Separation=label)
                       for label,g in receiver_test.groupby('Separation', observed=True) if len(g)]
    coverage_test = pd.concat(coverage_groups, ignore_index=True) if coverage_groups else pd.DataFrame()
    if not coverage_test.empty:
        display(coverage_test[['Separation','Model','RMSE','ADE','FDE','Frames','Trajectories']].round(4))

    fig, axes = plt.subplots(1, 2, figsize=(14,5))
    # Limit curves to horizons supported by at least 100 actual frames; full table retained.
    for name,g in horizon_test[horizon_test.Frames >= 100].groupby('Model',sort=False):
        axes[0].plot(g.Seconds,g.RMSE,label=name)
    axes[0].set(xlabel='Seconds after throw',ylabel='RMSE (yards)',title='Held-out error by forecast horizon')
    axes[0].legend(fontsize=8)
    focus = role_test[role_test.Role.isin(['Targeted Receiver','Defensive Coverage'])]
    focus.pivot(index='Role', columns='Model',values='RMSE').reindex(columns=[x[0] for x in MODEL_SPECS]).plot.bar(ax=axes[1],rot=0)
    axes[1].set(xlabel='Player role',ylabel='RMSE (yards)',title='Held-out error by player role')
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    save_figure(fig,'all_models_role_horizon_test.png')
    plt.show()

    if not coverage_test.empty:
        ax = coverage_test.pivot(index='Separation',columns='Model',values='RMSE').reindex(
            index=['0–2 yd','2–5 yd','5+ yd'],columns=[x[0] for x in MODEL_SPECS]).plot.bar(rot=0,figsize=(10,5))
        ax.set(xlabel='Nearest defender at release',ylabel='RMSE (yards)',title='Held-out receiver error by defender proximity')
        plt.tight_layout()
        save_figure(ax.figure,'all_models_receiver_separation_test.png')
        plt.show()


    contrasts = [('RQ1: Attention vs GRU','attention','gru'),
                 ('RQ2: Transformer vs GRU','transformer','gru'),
                 ('RQ2: Transformer vs Attention','transformer','attention')]
    rq_results = pd.DataFrame([{'Comparison':name,**paired_game_bootstrap(test_predictions,c,r)}
                               for name,c,r in contrasts])
    display(rq_results.round(4))



    for _,row in rq_results.iterrows():
        print(f"{row['Comparison']}: {row['Reduction (%)']:+.2f}% RMSE reduction; "
              f"delta {row['Delta RMSE']:+.4f} yd, 95% CI [{row['CI lower']:+.4f}, "
              f"{row['CI upper']:+.4f}] — {interpret(row)}.")
    if (rq_results.iloc[1:]['CI upper'] < 0).all():
        print('RQ2 conclusion: the Transformer improves on both GRU models on the held-out games.')
    elif (rq_results.iloc[1:]['Delta RMSE'] < 0).all():
        print('RQ2 conclusion: the Transformer has lower point-estimate error than both, but improvement over both is not established by the intervals.')
    else:
        print('RQ2 conclusion: the Transformer does not have lower observed RMSE than both baselines.')

    # Role-specific RQ1 effects: positive reductions favor cross-player context.
    for role,g in test_predictions.groupby('role'):
        if g[GAME_KEYS].drop_duplicates().shape[0] >= 2:
            row = paired_game_bootstrap(g,'attention','gru')
            print(f"RQ1 — {role}: {row['Reduction (%)']:+.2f}% RMSE reduction "
                  f"(95% delta CI [{row['CI lower']:+.4f}, {row['CI upper']:+.4f}] yd).")

    fig, ax = plt.subplots(figsize=(10,4))
    y = np.arange(len(rq_results))
    ax.errorbar(rq_results['Delta RMSE'],y,
                xerr=np.maximum(0,np.vstack([rq_results['Delta RMSE']-rq_results['CI lower'],
                                             rq_results['CI upper']-rq_results['Delta RMSE']])),fmt='o',capsize=4)
    ax.axvline(0,color='black',linestyle='--')
    ax.set(yticks=y,yticklabels=rq_results.Comparison,xlabel='Candidate − reference RMSE (yards)',
           title='Paired held-out RMSE differences (95% game bootstrap CI)')
    ax.invert_yaxis()
    plt.tight_layout()
    save_figure(fig,'research_question_bootstrap.png')
    plt.show()

    if SAVE_FIGURES:
        for name,df in [('validation_model_comparison',validation_comparison),('test_model_comparison',test_comparison),
                        ('test_role_breakdown',role_test),('test_horizon_breakdown',horizon_test),
                        ('test_coverage_breakdown',coverage_test),('research_question_results',rq_results)]:
            df.to_csv(FIG_DIR/f'{name}.csv',index=False)
    return test_comparison, rq_results
