import subprocess

# Job de Colab: prueba corta del brazo H-Net (ticket 16 de vigia/.scratch/mf-moe-olvido).
# mamba_ssm se instala sin compilar CUDA y con tope de tiempo: solo sirve para comparar el Mamba-2 propio.
cmd = r"""
set -u
L=/content/hnet.log
rm -rf /content/mf-moe && mkdir -p /content/mf-moe && cd /content/mf-moe && unzip -q -o /content/vigia-colab.zip
pip install -q "transformers==5.19.0" > /dev/null 2>&1
pip install -q --no-deps -e /content/mf-moe > /dev/null 2>&1
MAMBA_SKIP_CUDA_BUILD=TRUE CAUSAL_CONV1D_SKIP_CUDA_BUILD=TRUE timeout 600 pip install -q --no-deps --no-build-isolation einops mamba-ssm > /content/pip.log 2>&1 || echo "mamba_ssm no instalado" >> $L
python -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name())" >> $L
python -m colab.hnet_smoke /content/hnet.json >> $L 2>&1 || { echo "FALLA hnet" >> $L; exit 1; }
echo "HNET_FIN" >> $L
"""
r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=False)
print(r.stdout[-1500:], r.stderr[-1500:], "EXIT", r.returncode)
