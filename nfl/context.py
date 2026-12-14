import numpy as np
from .config import PLAY_KEYS, HISTORY_STEPS, K_NEIGHBORS, NEIGHBOR_DIM

def attach_neighbor_context(records, tracking, k=K_NEIGHBORS):
    by_play = {}
    for r in records:
        by_play.setdefault((r['week'], r['game_id'], r['play_id']), []).append(r)

    cols = PLAY_KEYS + ['nfl_id', 'frame_id', 'x', 'y', 's', 'a', 'dir', 'o',
                        'player_role', 'player_side']
    for play_key, play in tracking[cols].groupby(PLAY_KEYS, sort=False):
        targets = by_play.get(play_key, [])
        if not targets:
            continue
        tracks = {int(pid): g.sort_values('frame_id')
                  for pid, g in play.groupby('nfl_id', sort=False)}
        # Cache local features by (player, cutoff) within the play.
        cache = {}
        def observed_track(pid, cutoff):
            key = (pid, cutoff)
            if key in cache:
                return cache[key]
            g = tracks[pid]
            g = g.loc[g['frame_id'] <= cutoff].tail(HISTORY_STEPS)
            required = ['x', 'y', 's', 'a', 'dir', 'o', 'frame_id']
            if (len(g) < 2 or g['frame_id'].iloc[-1] != cutoff
                    or not np.isfinite(g[required].to_numpy(dtype=float)).all()):
                cache[key] = None
                return None
            xy = g[['x', 'y']].to_numpy(dtype=np.float32)
            gap = np.diff(g['frame_id'].to_numpy(dtype=np.float32))
            if (gap <= 0).any():
                cache[key] = None
                return None
            vel = np.zeros_like(xy)
            vel[1:] = np.diff(xy, axis=0) / gap[:, None]
            vel[0] = vel[1]
            direction = np.deg2rad(g['dir'].to_numpy(dtype=np.float32))
            orientation = np.deg2rad(g['o'].to_numpy(dtype=np.float32))
            features = np.column_stack([
                (xy - xy[-1]) / 10.0,
                g['s'].to_numpy(dtype=np.float32) / 10.0,
                g['a'].to_numpy(dtype=np.float32) / 10.0,
                np.sin(direction), np.cos(direction),
                np.sin(orientation), np.cos(orientation), vel
            ]).astype(np.float32)
            last = g.iloc[-1]
            cache[key] = (features, xy[-1], str(last['player_role']), str(last['player_side']))
            return cache[key]

        for r in targets:
            own = tracks[r['nfl_id']].iloc[-1]
            cutoff = own['frame_id']
            candidates = []
            for pid in tracks:
                if pid == r['nfl_id']:
                    continue
                obs = observed_track(pid, cutoff)
                if obs is None:
                    continue
                hist, release, role, side = obs
                dist = float(np.linalg.norm(release - r['release']))
                candidates.append((dist, pid, obs))
            candidates.sort(key=lambda v: (v[0], v[1]))
            neighbors = np.zeros((k, HISTORY_STEPS, NEIGHBOR_DIM), dtype=np.float32)
            lengths = np.zeros(k, dtype=np.int64)
            ids = np.full(k, -1, dtype=np.int64)
            for j, (_, pid, (hist, release, role, side)) in enumerate(candidates[:k]):
                h = hist.copy()
                h[:, :2] += (release - r['release']) / 10.0
                flags = np.tile([role == 'Targeted Receiver', role == 'Defensive Coverage',
                                 side == str(own['player_side'])], (len(h), 1))
                neighbors[j, :len(h)] = np.column_stack([h, flags])
                lengths[j] = len(h)
                ids[j] = pid
            r['neighbors'] = neighbors
            r['neighbor_lengths'] = lengths
            r['neighbor_ids'] = ids
    assert all('neighbors' in r for r in records)
