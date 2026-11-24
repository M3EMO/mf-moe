"""Prueba corta del brazo H-Net en una GPU (ticket 16 de vigia/.scratch/mf-moe-olvido), antes del piloto:
- segundos por paso y memoria de H-Net contra el brazo sobre bytes, con el mismo lote, para proyectar el costo;
- bytes por chunk al final de los pasos;
- el Mamba-2 propio contra `mamba_ssm` con los mismos pesos, si el paquete se instaló (sin compilar CUDA).
Uso: python -m colab.hnet_smoke SALIDA.json [PASOS]
"""

import json
import random
import sys
import time
import types

import torch

from mf_moe.hnet import Mamba2, build_hnet
from mf_moe.model import PAD, build
from mf_moe.sequential import task_order
from mf_moe.train import adamw, encode, sample


def measure(model, n: int, task: str, batch: int = 128) -> dict:
    rng, opt = random.Random(0), adamw(model)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    losses, t0 = [], None
    for i in range(n):
        if i == 10:  # los primeros pasos compilan y calientan la memoria
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        ids, labels = encode([sample([task], rng, True, None, set()) for _ in range(batch)], "cuda")
        with torch.autocast("cuda", torch.bfloat16):
            out = model(input_ids=ids, labels=labels)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(out.loss))
    torch.cuda.synchronize()
    res = {"seg_por_paso": (time.perf_counter() - t0) / (n - 10), "mem_gb": torch.cuda.max_memory_allocated() / 1e9,
           "loss_inicial": losses[0], "loss_final": sum(losses[-20:]) / 20}  # fmt: skip
    if hasattr(model, "router_valid"):
        st = model.model.last
        res["bytes_por_chunk"] = float(st["real"].sum() / (st["b"] & st["real"]).sum())
        res["no_pad"] = float((ids != PAD).float().mean())
    return res


def vs_mamba_ssm() -> dict:
    sys.modules.setdefault("selective_scan_cuda", types.ModuleType("selective_scan_cuda"))  # Mamba-1, sin compilar
    try:
        from mamba_ssm.modules.mamba2 import Mamba2 as Ref
    except Exception as e:  # noqa: BLE001  el paquete es opcional: la prueba en CPU ya usa la recurrencia ingenua
        return {"mamba_ssm": f"no disponible: {e!r}"[:400]}
    torch.manual_seed(0)
    ours = Mamba2(512).cuda()
    ref = Ref(d_model=512, d_state=128, d_conv=4, expand=2, headdim=64, use_mem_eff_path=False).cuda()
    keys = ref.load_state_dict(ours.state_dict(), strict=False)
    x = torch.randn(2, 300, 512, device="cuda")
    with torch.no_grad():
        a, b = ours(x), ref(x)
    return {"mamba_ssm_error_relativo": float((a - b).norm() / b.norm()), "claves": str(keys)}


def main() -> None:
    out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 210
    task = task_order(0)[0]
    log = {"tarea": task, "pasos": n, "gpu": torch.cuda.get_device_name()}
    log["mamba"] = vs_mamba_ssm()
    print(json.dumps(log["mamba"]), flush=True)
    for name, make in (("bytes", lambda: build(12, seed=0)), ("hnet", lambda: build_hnet(12, seed=0))):
        log[name] = measure(make().cuda(), n, task)
        print(name, json.dumps(log[name]), flush=True)
        with open(out, "w") as f:
            json.dump(log, f, indent=1)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
