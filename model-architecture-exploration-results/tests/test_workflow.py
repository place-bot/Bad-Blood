"""Small synthetic software checks; no synthetic result is a BP accuracy claim."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from data_io import Split, development
from modality_se.model import ModalitySE
from personalize import fit, infer, load
from predict import predict
from prepare_personal import split_person
from rolling_core import configure
from train import run, evaluate


class Workflow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)
        torch.set_num_threads(2)
        rng = np.random.default_rng(8)
        manifest = json.loads((ROOT/'examples/manifest.example.json').read_text())
        for role in ('train','validation','test'):
            folder = self.work/role
            folder.mkdir()
            n = 32 if role == 'train' else 16
            x = rng.uniform(size=(n,2,1250)).astype('float32')
            y = np.column_stack((110+np.arange(n)*.5, 60+np.arange(n)*.2)).astype('float32')
            ids = np.array([f'{role}_{i//8}' for i in range(n)])
            for name, value in [('waves',x),('y',y),('subjects',ids)]:
                np.save(folder/f'{name}.npy',value)
            manifest['splits'][role] = [dict(waves=str(folder/'waves.npy'),
                labels=str(folder/'y.npy'),subjects=str(folder/'subjects.npy'))]
        self.manifest = self.work/'manifest.json'
        self.manifest.write_text(json.dumps(manifest))

    def args(self, mode, output, stage='population', population=None, resume=False, stop=None):
        config = self.work/f'{mode}.json'
        if not config.exists():
            value=json.loads((ROOT/f'configs/{mode}.json').read_text())
            for section in ('population','pair'):
                value[section].update(max_epochs=2,batch_size=16)
            config.write_text(json.dumps(value))
        return argparse.Namespace(device='cpu',threads=2,config=config,stage=stage,
            population=population,manifest=self.manifest,output=output,seed=42,
            resume=resume,stop_after_epoch=stop)

    def quiet_run(self, args):
        with contextlib.redirect_stdout(io.StringIO()):
            return run(args)

    def test_train_pair_predict_and_resume_both_modalities(self):
        for mode in ('ppg','dual'):
            full, resumed, pair = [self.work/f'{mode}_{s}' for s in ('full','resumed','pair')]
            done = self.quiet_run(self.args(mode,full))
            self.assertEqual(done['status'],'complete')
            self.assertFalse(done['test_used'])
            self.quiet_run(self.args(mode,resumed,stop=1))
            self.quiet_run(self.args(mode,resumed,resume=True))
            a,b=[torch.load(p/'last.pt',weights_only=False,map_location='cpu') for p in (full,resumed)]
            for key in a['state_dict']:
                self.assertTrue(torch.equal(a['state_dict'][key],b['state_dict'][key]),key)
            best=torch.load(full/'best.pt',weights_only=False,map_location='cpu')
            self.assertEqual(sum(v.numel() for _,v in ModalitySE(mode).named_parameters()),38296)
            done=self.quiet_run(self.args(mode,pair,'pair',full/'best.pt'))
            self.assertEqual(done['status'],'complete')
            pair_saved=torch.load(pair/'best.pt',weights_only=False,map_location='cpu')
            pair_resumed=self.work/f'{mode}_pair_resumed'
            self.quiet_run(self.args(mode,pair_resumed,'pair',full/'best.pt',stop=1))
            self.quiet_run(self.args(mode,pair_resumed,'pair',full/'best.pt',resume=True))
            pa,pb=[torch.load(p/'last.pt',weights_only=False,map_location='cpu') for p in (pair,pair_resumed)]
            for key in pa['state_dict']:
                self.assertTrue(torch.equal(pa['state_dict'][key],pb['state_dict'][key]),key)
            for key,value in best['state_dict'].items():
                self.assertTrue(torch.equal(value,pair_saved['state_dict']['encoder.'+key]),key)
            x=np.load(self.work/'test/waves.npy')[:3]
            pred=predict(full/'best.pt',x)
            self.assertEqual(pred.shape,(3,2))
            self.assertTrue(np.isfinite(pred).all())
            if mode=='ppg':
                np.testing.assert_array_equal(pred,predict(full/'best.pt',x[:,1:]))
            evaluate(argparse.Namespace(device='cpu',checkpoint=full/'best.pt',
                manifest=self.manifest,split='test',output=self.work/f'{mode}_evaluation'))
            metrics=json.loads((self.work/f'{mode}_evaluation/metrics.json').read_text())
            self.assertEqual(metrics['n_patients'],2)
            self.assertIn('within_15',metrics['macro'])
            # Pair sources are directly loadable by the existing personal interface.
            source,metadata=load(pair/'best.pt')
            configure(source,'tail')
            self.assertEqual(sum(p.numel() for p in source.parameters() if p.requires_grad),33336)
            # Altered settings may not silently continue an old run.
            changed=self.args(mode,resumed,resume=True)
            d=json.loads(changed.config.read_text());d['population']['lr']=.002
            changed.config.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,'Resume requires'):
                self.quiet_run(changed)

    def test_independent_people_and_same_person_pairs(self):
        d=Split(self.manifest,'train','ppg')
        refs=d.references(42)
        self.assertTrue(np.all(refs != np.arange(len(d))))
        np.testing.assert_array_equal(d.ids,d.ids[refs])
        path=self.work/'validation/subjects.npy'
        np.save(path,np.array(['train_0']*16))
        with self.assertRaisesRegex(ValueError,'Participant overlap'):
            development(self.manifest,'dual')

    def test_shards_indices_and_signal_validation(self):
        doc=json.loads(self.manifest.read_text())
        spec=doc['splits']['train'][0]
        np.save(self.work/'first.npy',np.arange(0,16))
        np.save(self.work/'second.npy',np.arange(16,32))
        doc['splits']['train']=[dict(spec,indices=str(self.work/'first.npy')),
                                dict(spec,indices=str(self.work/'second.npy'))]
        self.manifest.write_text(json.dumps(doc))
        parts,_=development(self.manifest,'dual')
        original=np.load(self.work/'train/waves.npy')
        rows=np.array([31,1,16,4,0])
        np.testing.assert_array_equal(parts['train'].waves(rows),original[rows])
        # Invalid active signals fail rather than disappearing from the cohort.
        original[2,1]=0
        np.save(self.work/'train/waves.npy',original)
        with self.assertRaisesRegex(ValueError,'nonflat'):
            Split(self.manifest,'train','ppg')

    def test_personal_split_tail_fit_and_mask(self):
        rng=np.random.default_rng(9)
        x=rng.uniform(size=(30,2,1250)).astype('float32')
        y=np.column_stack([110+np.arange(30)*.2,65+np.arange(30)*.1]).astype('float32')
        start=np.arange(30)*20.
        x,y,start,end,s,q=split_person(dict(x=x,y=y,start=start,end=start+10),'dual')
        self.assertEqual(len(s),24)
        self.assertEqual(len(q),6)
        self.assertGreaterEqual(start[q[0]],end[s[-1]]+10)
        for mode in ('ppg','dual'):
            ckpt=ROOT/'02_personalized_model/source_reference_weights'/f'{mode}_pair_population_seed42.pt'
            source,saved=load(ckpt)
            out=self.work/f'person_{mode}'
            fit(ckpt,dict(x=x[s],y=y[s],start=start[s],end=end[s]),out)
            pred=infer(out,x[q])
            self.assertEqual(pred.shape,(6,2))
            self.assertTrue(np.isfinite(pred).all())
            for endpoint in (0,1):
                _,new=load(out/f'tail_endpoint{endpoint}.pt')
                self.assertEqual(new['scope'],'tail')
                for key,value in saved['state_dict'].items():
                    if (not key.startswith(('change.','encoder.body.6.','encoder.gates.6.'))
                            or 'running_' in key or 'num_batches_tracked' in key):
                        self.assertTrue(torch.equal(value,new['state_dict'][key]),key)
            record=json.loads((out/'selection.json').read_text())
            self.assertFalse(record['final_test_used'])
            if mode=='ppg':
                np.testing.assert_array_equal(pred,infer(out,x[q,1:]))
                changed=x[q].copy();changed[:,0]=1-changed[:,0]
                np.testing.assert_array_equal(pred,infer(out,changed))

    def test_all_twelve_reference_checkpoints_load(self):
        x=np.random.default_rng(10).uniform(size=(2,2,1250)).astype('float32')
        for mode in ('ppg','dual'):
            for seed in (42,43,44):
                p=ROOT/'01_population_model/reference_weights'/f'{mode}_population_seed{seed}.pt'
                self.assertEqual(predict(p,x).shape,(2,2))
                p=ROOT/'02_personalized_model/source_reference_weights'/f'{mode}_pair_population_seed{seed}.pt'
                model,saved=load(p)
                self.assertEqual(saved['modality'],mode)


if __name__=='__main__':unittest.main()
