from pathlib import Path
import torch,sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent/"runtime"))
from tasks19 import *
from launch19 import design
from model19 import Xavier19,metrics
from eval19 import choose
from train19 import load_checkpoint

class TestStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
    def test_time(self):
        for n in [1,2]:
            p=design("full",n,5.4)
            self.assertEqual(p["waves"]*p["seconds"],19440)
            self.assertEqual(len(p["tasks"]),6)
            self.assertEqual(len(p["tasks"])*len(p["arms"]),18)
            for i in range(n):self.assertEqual(len(p["tasks"][i::n]),p["waves"])
            with self.assertRaises(ValueError):design("full",n,4.99)
    def test_capacity(self):
        for size in [20,50]:
            m=Xavier19(size)
            self.assertTrue(size*1e6<=sum(p.numel() for p in m.parameters())<(size+1)*1e6)
            del m
    def test_public(self):
        for k in DOMAINS:
            x,y=batch(k,900017,10,"cpu")
            xx,yy=batch(k,900017,10,"cpu")
            self.assertTrue(torch.equal(x,xx) and torch.equal(y,yy))
            self.assertTrue(torch.all(x[:,-1,35]==1))
            self.assertEqual(x.shape,(10,18,96))
            self.assertEqual(y.shape,(10,16))
            self.assertTrue(torch.all(x[:,:,48:]==0))
    def test_graph(self):
        for k in ["graph","binding"]:
            for d in ([1,3,8,12] if k=="graph" else [1]):
                x,y=world(k,229,24,"cpu",True,d)
                for a,b in zip(x,y):
                    table={int(r[:16].argmax()):int(r[16:32].argmax()) for r in a[:-1] if r[32]}
                    cur=int(a[-1,:16].argmax())
                    for _ in range(d):cur=table[cur]
                    self.assertEqual(cur,int(b.argmax()))
    def test_counterfactual(self):
        x,y=world("causal",900,256,"cpu")
        z,w=world("causal",900,256,"cpu",True)
        self.assertTrue(torch.equal(y,w) and torch.all(z[:,10:12]==0))
        self.assertTrue(torch.equal(x[:,:10],z[:,:10]))
        alt=(x[:,10,0]==x[:,10,16]).long()
        expected=torch.where(alt.bool(),x[:,-1,0],x[:,-1,1])
        self.assertTrue(torch.equal((expected+1)/2,y[:,0]))
    def test_strings(self):
        x,_=world("strings",331,128,"cpu")
        z,_=world("strings",331,128,"cpu",True)
        self.assertTrue(torch.equal(x[:,:,:16],z[:,:,:16]))
        self.assertTrue(torch.equal(x[:,:16,16:32].view(128,16,4,4).argmax(3)^2,z[:,:16,16:32].view(128,16,4,4).argmax(3)))
    def test_tools(self):
        x,y=world("tools",991,64,"cpu",depth=3)
        import itertools
        for a,b in zip(x,y):
            moves=a[:4,:8]*a[:4,16:24]
            target=a[-1,:8]*a[-1,16:24]
            best=[]
            for d in range(5):
                best=[combo for combo in itertools.combinations(range(4),d) if torch.equal(moves[list(combo)].prod(0),target)]
                if best:break
            self.assertTrue(any((c[0] if c else 4)==int(b.argmax()) for c in best))
    def test_active(self):
        torch.manual_seed(19)
        model=Xavier19(20).eval()
        h,pool,answers,q,y=episode(73,4,"rare")
        used=torch.zeros(4,8,dtype=torch.bool)
        for step in range(3):
            selected=choose(model,h,pool,used)
            row=torch.arange(len(h))
            self.assertFalse(used[row,selected].any())
            changed=answers.clone()
            changed[~used]*=-1
            self.assertTrue(torch.equal(selected,choose(model,h,pool,used)))
            used[row,selected]=True
            teach(h,step,pool[row,selected],answers[row,selected])
    def test_instruction(self):
        x=instruction("start 4 reflect then subtract then double","cpu")
        self.assertEqual(int(x[0,0,:16].argmax()),4)
        self.assertEqual(x[0,1:4,16:20].argmax(1).tolist(),[3,1,2])
        with self.assertRaises(ValueError):instruction("start 0 unknown","cpu")
if __name__=="__main__":unittest.main(verbosity=2)
