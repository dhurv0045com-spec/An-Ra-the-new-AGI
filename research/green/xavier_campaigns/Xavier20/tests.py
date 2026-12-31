"""Regression tests using the actual offline payload, with no downloads or GPU."""
import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path
from build import book, sources

import torch
from torch.nn import functional as F

torch.set_num_threads(1)
tmp=tempfile.TemporaryDirectory()
env={}
for cell in json.loads(book.read_bytes())["cells"]:
    if cell["cell_type"]!="code":continue
    code="".join(cell["source"])
    ast.parse(code)
    if cell["id"] in ("config","unpack"):
        exec(code,env)
        env["BASE"]=Path(tmp.name)
sys.path.insert(0,str(env["SRC"]))
from model20 import ARMS, OLD, NEW, occurrence, schedule, actions, Xavier20
from tasks19 import world
from launch20 import design
from experiments.nova.neuro_bma import NovaScoutV2


class Checks(unittest.TestCase):
    def test_payload(self):
        self.assertLess(book.stat().st_size,900000)
        self.assertEqual(json.loads(env["raw"]),sources()[0])
        self.assertEqual(env["MODE"],"full")
        self.assertGreaterEqual(env["TRAIN_HOURS"],5)

    def test_lanes(self):
        for lanes in (1,2):
            p=design("full",lanes,6)
            self.assertEqual(p,json.loads(json.dumps(p)))
            self.assertEqual(p["waves"]*p["seconds"],21600)
            self.assertEqual(24,len(p["tasks"])*len(p["arms"]))

    def test_depth_and_balance(self):
        for arm in ARMS:
            for weak in OLD:
                quality={task:float(task!=weak) for task in OLD}
                tasks=[schedule(arm,t,quality) for t in range(1600)]
                self.assertTrue(all(tasks.count(task)==240 for task in NEW))
                self.assertTrue(all(tasks.count(task)>=40 for task in OLD))
                seen=[occurrence("graph",i) for i in range(tasks.count("graph"))]
                self.assertGreaterEqual(seen.count(2),10)
                self.assertEqual(seen.count(2),len(seen)//4)

    def test_subsets(self):
        for depth in range(1,5):
            x,_=world("tools",depth,512,"cpu",depth=depth)
            mask=x[:,:4,:8]*x[:,:4,16:24]
            state=x[:,-1,:8].clone()
            goal=x[:,-1,16:24]
            for _ in range(depth):
                v,d=actions(mask,state,goal)
                self.assertTrue(v.any(1).all())
                self.assertTrue((d<=depth).all())
                for i in range(4):
                    _,after=actions(mask,state*mask[:,i],goal)
                    self.assertTrue(torch.equal(v[:,i],after==d-1))
                act=v.long().argmax(1)
                state*=torch.where((act<4)[:,None],mask[torch.arange(len(x)),act.clamp_max(3)],1.)
            self.assertTrue(torch.equal(state,goal))

    def test_unreachable(self):
        state=torch.ones(1,8)
        ok,d=actions(torch.ones(1,4,8),state,-state)
        self.assertFalse(ok.any())
        self.assertEqual(d.item(),99)

    def test_hyperion_and_serial(self):
        torch.manual_seed(20)
        m=Xavier20(20).eval()
        x,y=world("graph",8001,4,"cpu")
        out=m(x)
        torch.testing.assert_close(out,torch.cat([m(a) for a in x.split(1)]),atol=1e-5,rtol=1e-5)
        out.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        m.mix.enabled=False
        self.assertFalse(torch.equal(m(x),out))
        m.mix.enabled=True
        self.assertTrue(torch.equal(m(x),out))
        self.assertGreater(sum(p.numel() for p in m.parameters()),20_000_000)

    def test_scout(self):
        scout=NovaScoutV2()
        self.assertEqual(sum(p.numel() for p in scout.parameters()),244898)

    def test_skills(self):
        from skills import CyclicSkills, acquire
        m=CyclicSkills(capacity=1)
        self.assertFalse(m.propose("bad",[(0,1),(1,2),(2,3)],[(3,9),(4,5)]))
        self.assertFalse(m.propose("ambiguous",[(0,1),(2,3),(4,5)],[(1,2),(3,4)]))
        self.assertTrue(m.propose("a",[(0,1),(1,2),(2,3)],[(3,4),(4,5)]))
        self.assertFalse(m.propose("b",[(0,2),(1,3),(2,4)],[(3,5),(4,6)]))
        self.assertIsNone(m.execute(["unknown"],2))
        bank,log=acquire()
        self.assertTrue(log["earlier_slots_unchanged"])
        self.assertEqual(bank.execute([0,1,2,3],3),9)

    def test_csv(self):
        from field import scenario, read_flags
        with tempfile.TemporaryDirectory() as root:
            demo,work,goal,apply=scenario(Path(root),6,24)
            initial=work.read_bytes()
            self.assertEqual(len(read_flags(goal)),24)
            apply(0)
            apply(0)
            self.assertEqual(work.read_bytes(),initial)

    def test_tool_loss(self):
        m=Xavier20(20)
        x,y=world("tools",3400,8,"cpu",depth=3)
        z,l=m.auxiliary(x,"tools")
        self.assertTrue(torch.isfinite(l))
        l.backward()
        self.assertGreater(float(m.transition[0].weight.grad.abs().sum()),0.)


if __name__=="__main__":unittest.main()
