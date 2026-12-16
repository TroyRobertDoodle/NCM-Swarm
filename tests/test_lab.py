import json,os,unittest
import numpy as np
from lab.assets import ROOT
from lab.sudoku import CELLS,SEPS,parse,valid,transform,invert,bounded_solver
from lab.bench import SPLITS
from lab.policy import solve,schedule,CAPS
example=json.loads((ROOT/'web/examples.json').read_text())[0]
board=example['board']
answer='165438792842957316973216458517824639428369571396175284681743925234591867759682143'
target=parse(answer)[1:-1]
class Fake:
    def __init__(self,hit=-1):self.hit=hit
    def sync(self):pass
    def batch(self,p,seed,scheme,ids,guidance):
        return [target if i==self.hit else p[1:-1] for i in ids],None
class Tests(unittest.TestCase):
    def test_splits(self):
        all_ids=sum(SPLITS.values(),[])
        self.assertEqual(len(set(all_ids)),640)
        self.assertEqual(len(all_ids),640)
        self.assertTrue(set(all_ids)<=set(range(2000)))
    def test_validation(self):
        for x in ['0'*80,'0'*82,'00x'+'0'*78,'11'+'0'*79,'a'*81,'1'+'0'*8+'1'+'0'*71]:
            with self.assertRaises(ValueError):parse(x)
        self.assertTrue(np.array_equal(parse(board),parse(board.replace('0','.'))))
    def test_units(self):
        clues=parse(board)[1+CELLS]
        self.assertTrue(valid(target,clues))
        for i in range(89):
            bad=target.copy();bad[i]=0
            self.assertFalse(valid(bad,clues))
        wrong=clues.copy();wrong[0]=9
        self.assertFalse(valid(target,wrong))
        self.assertFalse(valid(target[:-1],clues))
    def test_symmetries(self):
        for i in range(129):
            p,m=transform(parse(board),i,123)
            solved,_=transform(parse(answer),i,123)
            self.assertTrue(valid(solved[1:-1],p[1+CELLS]))
            self.assertTrue(np.array_equal(invert([solved[1:-1]],[m])[0],target))
    def test_caps(self):
        for cap in CAPS:
            self.assertEqual([i for batch,_ in schedule(cap) for i in batch],list(range(cap)))
            r=solve(Fake(),board,cap=cap)
            self.assertEqual(r['candidates'],cap)
            self.assertIsNone(r['answer'])
        for cap in [0,3,True,130]:
            with self.assertRaises(ValueError):solve(Fake(),board,cap=cap)
    def test_stop(self):
        for hit,n in [(0,1),(1,5),(4,5),(12,17),(65,97),(125,129)]:
            r=solve(Fake(hit),board,cap=129)
            self.assertEqual(r['candidates'],n)
            self.assertEqual(r['answer'],answer)
    def test_classical(self):
        self.assertEqual(solve(None,board,'classical')['answer'],answer)
        self.assertEqual(bounded_solver(parse(board)[1+CELLS],cap=1)['nodes'],1)
        self.assertEqual(solve(Fake(),board,'hybrid')['method'],'guided_repair')
    @unittest.skipUnless(os.getenv('NCM_INTEGRATION')=='1','Set NCM_INTEGRATION=1 after fetch')
    def test_live_cpu(self):
        from lab.engine import Engine
        e=Engine('cpu')
        r=solve(e,board,seed=example['seed'])
        self.assertEqual(r['answer'],answer)
        self.assertEqual(r['candidates'],5)
        self.assertEqual(r['method'],'neural_retry')
if __name__=='__main__':unittest.main()
