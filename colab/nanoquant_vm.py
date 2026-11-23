import subprocess

# Job de Colab: NanoQuant sobre Granite MoE (ticket 08 del mapa littlebit-moe). Con BLOQUES = 1 es la prueba corta:
# un bloque, dos modos (pipeline completo y solo init). Con 24 es la corrida completa, con la fase global de KD.
BLOQUES = 24
cmd = r"""
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/content/nq.log
rm -rf /content/mf-moe && mkdir -p /content/mf-moe && cd /content/mf-moe && unzip -q -o /content/vigia-colab.zip
[ -d /content/NanoQuant ] || git clone -q https://github.com/SamsungLabs/NanoQuant /content/NanoQuant
git -C /content/NanoQuant checkout -q a9e0a43 || { echo "FALLA checkout" >> $L; exit 1; }
pip install -q -e /content/NanoQuant > /content/pip.log 2>&1 || { echo "FALLA pip" >> $L; exit 1; }
python -c "import transformers, torch; print('transformers', transformers.__version__, 'torch', torch.__version__)" >> $L
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> $L
python -m colab.nanoquant_moe /content/nq.json --bloques __B__ >> $L 2>&1 || { echo "FALLA nq" >> $L; exit 1; }
echo "NQ_FIN" >> $L
""".replace("__B__", str(BLOQUES))
r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=False)
print(r.stdout[-1500:], r.stderr[-1500:], "EXIT", r.returncode)
