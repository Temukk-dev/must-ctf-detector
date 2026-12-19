"""Comparable frozen-DINO, DINOv2-LoRA, and ViT baseline experiments."""
import csv, json, random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoModel
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report

ROOT=Path('research_run'); IMG=224; GRID=16; BATCH=8; EPOCHS=10
CLASSES=['Real','Masked/Inpainted composite','Full AI']
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE!='cuda': raise RuntimeError('CUDA required; refusing CPU training')
BF16=torch.cuda.is_bf16_supported()
TF=transforms.Compose([transforms.Resize((IMG,IMG)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

class ImageSet(Dataset):
    def __init__(self, rows): self.rows=rows
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; im=Image.open(r['path']).convert('RGB')
        mask=np.zeros((GRID,GRID),np.float32)
        if r.get('mask'):
            mask=np.asarray(Image.open(r['mask']).convert('L').resize((GRID,GRID),Image.Resampling.NEAREST),dtype=np.uint8).astype(np.float32)/255
        return TF(im),torch.tensor(r['label']),torch.from_numpy(mask)

class Net(nn.Module):
    def __init__(self, kind):
        super().__init__(); self.kind=kind
        if kind=='vit':
            self.backbone=AutoModel.from_pretrained('google/vit-base-patch16-224-in21k')
            hidden=self.backbone.config.hidden_size; self.registers=0; self.patch_size=16
            for p in self.backbone.parameters(): p.requires_grad=False
        else:
            base=AutoModel.from_pretrained('facebook/dinov2-with-registers-base')
            hidden=base.config.hidden_size; self.registers=4; self.patch_size=14
            if kind=='dinov2_lora':
                self.backbone=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,target_modules=['q_proj','v_proj'],lora_dropout=.1,bias='none'))
            else:
                self.backbone=base
                for p in self.backbone.parameters(): p.requires_grad=False
        self.cls=nn.Sequential(nn.LayerNorm(hidden),nn.Dropout(.2),nn.Linear(hidden,3))
        self.patch=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,1)) if kind!='vit' else None
    def forward(self,x):
        out=self.backbone(pixel_values=x).last_hidden_state
        cls=self.cls(out[:,0])
        if self.patch is None: return cls,None
        p=out[:,1+self.registers:]
        n=int((IMG/self.patch_size)**2)
        p=self.patch(p[:,:n]).squeeze(-1).view(-1,int(IMG/self.patch_size),int(IMG/self.patch_size))
        if p.shape[-1]!=GRID: p=F.interpolate(p[:,None],size=(GRID,GRID),mode='bilinear',align_corners=False)[:,0]
        return cls,p

def score(model, loader):
    model.eval(); ys=[]; probs=[]; preds=[]; ious=[]; dices=[]
    with torch.inference_mode():
        for x,y,m in loader:
            x=x.to(DEVICE)
            with torch.amp.autocast('cuda',dtype=torch.bfloat16,enabled=BF16): logits,pl=model(x)
            pr=F.softmax(logits.float(),-1).cpu().numpy(); ys.extend(y.numpy()); probs.extend(pr); preds.extend(pr.argmax(1))
            if pl is not None:
                pm=(torch.sigmoid(pl.float()).cpu().numpy()>.5); gt=m.numpy()>.5
                for j in range(len(y)):
                    if y[j].item()==1:
                        inter=np.logical_and(pm[j],gt[j]).sum(); union=np.logical_or(pm[j],gt[j]).sum()
                        ious.append(inter/(union+1e-8)); dices.append(2*inter/(pm[j].sum()+gt[j].sum()+1e-8))
    return {'accuracy':float(accuracy_score(ys,preds)),'macro_f1':float(f1_score(ys,preds,average='macro')),
            'auroc_ovr':float(roc_auc_score(ys,np.array(probs),multi_class='ovr')),
            'masked_patch_iou':float(np.mean(ious)) if ious else None,'masked_patch_dice':float(np.mean(dices)) if dices else None,
            'y_true':ys,'y_pred':preds}

def run(kind,seed,rows):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    train=DataLoader(ImageSet([r for r in rows if r['split']=='train']),batch_size=BATCH,shuffle=True,num_workers=0,pin_memory=True)
    val=DataLoader(ImageSet([r for r in rows if r['split']=='validation']),batch_size=BATCH,shuffle=False,num_workers=0,pin_memory=True)
    test=DataLoader(ImageSet([r for r in rows if r['split']=='test']),batch_size=BATCH,shuffle=False,num_workers=0,pin_memory=True)
    model=Net(kind).to(DEVICE); opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-4,weight_decay=.01)
    best=-1; bestpath=ROOT/f'{kind}_seed{seed}.pt'; hist=[]
    for ep in range(1,EPOCHS+1):
        model.train(); losses=[]
        for x,y,m in train:
            x=x.to(DEVICE); y=y.to(DEVICE); m=m.to(DEVICE); opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda',dtype=torch.bfloat16,enabled=BF16):
                logits,pl=model(x); loss=F.cross_entropy(logits,y)
                if pl is not None and (y==1).any(): loss=loss+F.binary_cross_entropy_with_logits(pl[y==1],m[y==1])
            loss.backward(); opt.step(); losses.append(float(loss.detach()))
        vm=score(model,val); rec={'epoch':ep,'train_loss':float(np.mean(losses)),**{k:v for k,v in vm.items() if k not in ('y_true','y_pred','probabilities')}}; hist.append(rec)
        print(kind,seed,rec,flush=True)
        (ROOT/f'{kind}_seed{seed}_history.json').write_text(json.dumps(hist,indent=2),encoding='utf-8')
        if vm['accuracy']>best:
            best=vm['accuracy']; torch.save(model.state_dict(),bestpath)
    model.load_state_dict(torch.load(bestpath,map_location=DEVICE,weights_only=True))
    result=score(model,test); result['best_validation_epoch']=max(hist,key=lambda z:z['accuracy'])['epoch']; result['best_validation_accuracy']=best
    result['classification_report']=classification_report(result.pop('y_true'),result.pop('y_pred'),target_names=CLASSES,output_dict=True,zero_division=0)
    (ROOT/f'{kind}_seed{seed}_test.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

def main():
    rows=json.loads((ROOT/'split_manifest.json').read_text(encoding='utf-8'))['samples']
    print('GPU',torch.cuda.get_device_name(0),'bf16',BF16,'samples',len(rows),flush=True)
    results={}
    # One shared, disjoint split; LoRA is repeated with 3 seeds. Baselines use seed 42.
    for kind,seeds in [('frozen_dinov2',[42]),('vit',[42]),('dinov2_lora',[42,7,123])]:
        for seed in seeds:
            key=f'{kind}_seed{seed}'; saved=ROOT/f'{kind}_seed{seed}_test.json'
            if saved.exists(): results[key]=json.loads(saved.read_text(encoding='utf-8'))
            else: results[key]=run(kind,seed,rows)
    (ROOT/'final_results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    with (ROOT/'final_results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['experiment','test_accuracy','macro_f1','auroc_ovr','masked_patch_iou','masked_patch_dice','best_val_accuracy','best_val_epoch'])
        for name,r in results.items(): w.writerow([name,r['accuracy'],r['macro_f1'],r['auroc_ovr'],r['masked_patch_iou'],r['masked_patch_dice'],r['best_validation_accuracy'],r['best_validation_epoch']])

if __name__=='__main__': main()
