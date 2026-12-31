"""Checks of pre-purchase learning, changing contexts and numerical safety."""
import sys,unittest
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"runtime"))
from xavier17 import Xavier17
from checks18 import NumericInterface
from belief18 import encode,prediction
from neural18 import demonstrations,descriptors,ContextModel,training_schedules
from stream18 import BeliefStream

class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(9182)
        cls.net=ContextModel(Xavier17())
        cls.h=demonstrations(8812,8,"cpu")
    def test_training_partitions(self):
        self.assertEqual(len(training_schedules().unique(dim=0)),49)
        forbidden={(0,1,1,1),(0,1,2,2),(0,1,0,1)}
        for s in training_schedules().tolist():self.assertNotIn(tuple(s),forbidden)
    def test_pre_query_invariance(self):
        before=encode(self.h)
        alternative=self.h.clone()
        alternative[:,10:,:16]*=-1
        alternative[:,10:,17]=0
        after=encode(alternative)
        self.assertTrue(torch.equal(descriptors(before),descriptors(after)))
        for p,q in zip(self.net.weights(before),self.net.weights(after)):
            self.assertTrue(torch.equal(p,q))
    def test_pending_or_invalid_old(self):
        x=torch.arange(36).reshape(3,12)
        alt=x.clone()
        alt[:,7:]^=255
        audit=NumericInterface(self.net)
        with torch.no_grad():
            a,b=audit(x),audit(alt)
        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
        self.assertTrue(torch.equal(a[:,:7],b[:,:7]))
        self.assertGreater((a[:,7:]-b[:,7:]).abs().sum(),0)
    def test_change_updates_are_causal(self):
        with torch.no_grad():
            original=BeliefStream()
            a=original.scores(encode(self.h),self.net)
            second=BeliefStream()
            b=torch.cat([second.scores(encode(h),self.net) for h in self.h.split(2)])
            torch.testing.assert_close(a,b,atol=1e-4,rtol=1e-5)
            torch.testing.assert_close(original.memory,second.memory,atol=1e-6,rtol=1e-5)
            self.assertEqual(original.memory.numel(),102)
            self.assertAlmostEqual(float(original.memory.sum()),1.,places=6)
            h=self.h.clone()
            h[4:,10:,8:16]*=-1
            c=BeliefStream().scores(encode(h),self.net)
            self.assertTrue(torch.equal(a[:4],c[:4]))
    def test_no_target_and_gradient_isolation(self):
        self.net.zero_grad(set_to_none=True)
        loss=self.net.loss(encode(self.h))
        self.assertTrue(torch.isfinite(loss) and loss>0)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in self.net.base.parameters()))
        for p in self.net.parameters():
            if p.requires_grad:self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all())
    def test_no_feedback_uniform(self):
        x=torch.ones(1,1,8)
        x[:,:,4:]=-1
        ev=encode(torch.zeros(1,13,20))
        p=prediction(ev,x,self.net(ev))
        self.assertEqual(int((p>0).sum()),70)
        torch.testing.assert_close(p.max(),torch.tensor(1/70))

if __name__=="__main__":unittest.main(verbosity=2)
