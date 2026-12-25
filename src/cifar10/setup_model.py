"""Build an isolated adapter from the pinned official source."""
from pathlib import Path
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
UP=HERE/'RectifiedFlow'
REV='5a1fd4dd3ea7db764ce370a84ce35f9c8b15fde6'

def build():
    assert subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip()==REV
    src=UP/'ImageGeneration'
    dst=HERE/'adapted'
    dst.mkdir(exist_ok=True)
    for name in ('models','configs'):
        shutil.copytree(src/name,dst/name,dirs_exist_ok=True)
    shutil.copyfile(src/'sde_lib.py',dst/'sde_lib.py')
    def change(file,original,replacement):
        p=dst/file
        s=p.read_text()
        assert s.count(original)==1
        p.write_text(s.replace(original,replacement))
    # This configuration has fir=False; avoid compiling the unrelated FIR extension.
    change('models/up_or_down_sampling.py','from op import upfirdn2d',
           'def upfirdn2d(*args, **kwargs):\n  raise RuntimeError("FIR disabled for this checkpoint")')
    change('models/ncsnpp.py','def forward(self, x, time_cond):','def forward(self, x, time_cond, interval_bias=None):')
    anchor='temb = modules[m_idx](self.act(temb))'
    change('models/ncsnpp.py',anchor,anchor+'\n      if interval_bias is not None:\n        temb = temb + interval_bias')

if __name__=='__main__':
    build()
