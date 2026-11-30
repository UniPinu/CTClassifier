"""Node ids of one planned track, in reveal order (mirrors app/web/src/components/flow/runState.ts)."""


def track_node_ids(track: dict, window: int = 3) -> list[str]:
    p, ys = track["id"], list(track["screenings"])
    back = ys[::-1]
    ids = []
    for i, y in enumerate(back):
        ids.append(f"{p}/scan:T{y}")
        ids.append(f"{p}/anchor" if i == 0 else f"{p}/walk:T{back[i - 1]}->T{y}")
        ids.append(f"{p}/cube:T{y}")
    for y in ys:
        ids += [f"{p}/enc:T{y}", f"{p}/emb:T{y}"]
    ids += [f"{p}/gru:T{y}" for y in ys[-window:]]
    return ids + [f"{p}/stage1", f"{p}/tracker", f"{p}/outcome"]
