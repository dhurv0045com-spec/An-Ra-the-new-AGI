"""Independent checks on the unpacked notebook runtime. Run with CUDA torch."""
from pathlib import Path
import unittest,sys,copy
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
del sys.argv[1]
import torch
from model21 import Xavier21, examples, milestones, lesson, OLD, NEW, DOMAINS
from eval21 import improves
from report21 import pair
from launch21 import design
from train21 import stream_hash,stamp
from tasks19 import world


class Protocol(unittest.TestCase):
    def test_schedule(self):
        from collections import Counter
        config = design("full")
        self.assertEqual(config["steps"],[23000,34500,57500,69000,80000])
        for lane in (0,1):
            self.assertEqual(Counter(v[0] for v in config["jobs"][lane::2]),{20:2,50:2})
        seq = [lesson(j,"full") for j in range(80000)]
        self.assertEqual(seq[:34500],seq[34500:69000])
        counts = Counter(name for name,_ in seq)
        self.assertEqual(set(counts[k] for k in OLD),{10900})
        self.assertEqual(set(counts[k] for k in NEW),{5100})

    def test_reject_unequal(self):
        a = dict(step=100,cfg=dict(batch=48),curve=[
            dict(step=k,counts={"graph":k},stream=str(k)) for k in milestones("smoke")])
        b = copy.deepcopy(a)
        pair(a,b,"smoke")
        b["curve"][1]["stream"] = "changed"
        with self.assertRaises(ValueError):
            pair(a,b,"smoke")

    def test_labels(self):
        # Reference labels by ordinary integer arithmetic, independent of the tensor simulator.
        for visit in range(30):
            x,y = examples("language",visit,2003,False,"x21","cpu")
            for row,label in zip(x,y):
                v = int(row[0,:16].argmax())
                ops = [int(r[16:20].argmax()) for r in row[1:17] if r[32]]
                self.assertIn(len(ops),(1,2,3,5))
                self.assertNotIn((3,2),list(zip(ops,ops[1:])))
                if len(ops)>1:
                    self.assertLess(v,15)
                for k in ops:
                    v = [v+1,v-1,v*2,15-v][k]%16
                self.assertEqual(v,int(label.argmax()))

    def test_hash_changes(self):
        x,y = examples("graph",2,2003,True,"x21","cpu")
        a = stream_hash("00"*32,"graph",x,y)
        self.assertNotEqual(a,stream_hash("00"*32,"graph",x,y.roll(1,-1)))
        self.assertNotEqual(a,stream_hash("00"*32,"graph",x.flip(0),y))

    def test_gates(self):
        a = dict(old=.6,new=.7,challenge=.8,utility=.5)
        self.assertFalse(improves(dict(a,old=.55,utility=.8),a))
        self.assertFalse(improves(dict(a,new=.5,utility=.8),a))
        self.assertFalse(improves(dict(a,challenge=.1,utility=.8),a))
        self.assertTrue(improves(dict(a,utility=.6),a))

    def test_model(self):
        torch.manual_seed(3)
        net = Xavier21(20).eval()
        initial = stamp(net)
        with torch.no_grad():
            x = torch.cat([world(k,300+j,2,"cpu",depth=2)[0] for j,k in enumerate(DOMAINS)])
            together = net(x)
            single = torch.cat([net(a) for a in x.split(1)])
            torch.testing.assert_close(together,single,rtol=1.e-4,atol=1.e-4)
            for k in ("tools","graph","language"):
                a = world(k,99,3,"cpu",depth=2)[0]
                torch.testing.assert_close(net(a),net.route(a,super(Xavier21,net).predict(a),k))
            net.structured = False
            net(x)
            net.structured = True
            self.assertEqual(stamp(net),initial)

    def test_zeroed_commands(self):
        net = Xavier21(20).eval()
        with torch.no_grad():
            net.operators.zero_()
            x,_ = world("language",11,4,"cpu",depth=8)
            torch.testing.assert_close(net.programs(x),torch.full((4,16),1/16))

    def test_corridor(self):
        from temporal21 import corridor,eval_key_door_planning
        for i in range(20):
            k = 218600+i
            a = eval_key_door_planning("latent_world_model_planner",k)
            self.assertEqual(corridor(k,None,True)["solved"],bool(a["success_pct"]))


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
