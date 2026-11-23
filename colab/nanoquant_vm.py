import subprocess

# Job de Colab: NanoQuant sobre Granite MoE (mapa littlebit-moe). Ticket 08: "--bloques 1" es la prueba corta y
# "--bloques 24" la corrida completa. Ticket 09: "--bloques 4 --barrido" prueba shrinkage y lotes en 4 bloques.
ARGS = "--bloques 4 --barrido"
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
python -m colab.nanoquant_moe /content/nq.json __ARGS__ >> $L 2>&1 || { echo "FALLA nq" >> $L; exit 1; }
echo "NQ_FIN" >> $L
""".replace("__ARGS__", ARGS)
r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=False)
print(r.stdout[-1500:], r.stderr[-1500:], "EXIT", r.returncode)
