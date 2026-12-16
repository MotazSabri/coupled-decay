# Evidence for flagged repositories

## libo-huang/preprompt  [adam_indirect]  (KDD 2026)

- argparse `configs/cifar100_preprompt_5e.py:27` --weight-decay default=0.0
- argparse `configs/cifar100_preprompt_5e.py:144` --weight_decay default=0.0005
- argparse `configs/cub_preprompt_5e.py:27` --weight-decay default=0.0
- argparse `configs/cub_preprompt_5e.py:144` --weight_decay default=0.0005
- argparse `configs/five_datasets_preprompt_5e.py:26` --weight-decay default=0.0
- argparse `configs/five_datasets_preprompt_5e.py:142` --weight_decay default=0.0005
- indirect `engines/prepromtp_engine.py:255` create_optimizer :: `optimizer1 = create_optimizer(args, [route_net_params])`
- indirect `engines/prepromtp_engine.py:250` create_optimizer :: `optimizer = create_optimizer(args, network_params)`
- indirect `engines/prepromtp_engine.py:252` create_optimizer :: `optimizer = create_optimizer(args, model)`
- indirect `trainers/preprompt_trainer.py:97` create_optimizer :: `optimizer1 = create_optimizer(args, [route_net_params])`

## Frank-lilinjie/CVPR26-QKD  [adam_wd_variable]  (CVPR 2026)

- Adam `models/quan_adapter.py:203` wd=expr:self.weight_decay :: `optimizer = optim.Adam(quantum_params, lr=self.init_lr, weight_decay=self.weight_decay)`
- Adam `models/quan_adapter.py:147` wd=absent:- :: `optimizer = optim.Adam(`
- config `exps/cifar/quan_adapter.json` weight_decay=0.0005
- config `exps/cub/quan_adapter.json` weight_decay=0.0005
- config `exps/ina/quan_adapter.json` weight_decay=0.005
- config `exps/inr/quan_adapter.json` weight_decay=0.005
- config `exps/omni/quan_adapter.json` weight_decay=0.0005
- config `exps/vtab/quan_adapter.json` weight_decay=0.005
- optimizer setting `exps/cifar/quan_adapter.json` optimizer=sgd
- optimizer setting `exps/cub/quan_adapter.json` optimizer=sgd
- optimizer setting `exps/ina/quan_adapter.json` optimizer=sgd
- optimizer setting `exps/inr/quan_adapter.json` optimizer=sgd
- optimizer setting `exps/omni/quan_adapter.json` optimizer=sgd
- optimizer setting `exps/vtab/quan_adapter.json` optimizer=sgd
- indirect `models/quan_adapter.py:100` get_optimizer :: `optimizer = self.get_optimizer(self._network.backbone)`

## ZhouKanglei/BriMA  [adam_wd_unresolved]  (CVPR 2026)

- Adam `models/adam.py:15` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `models/asal.py:123` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `models/der.py:19` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `models/derpp.py:25` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `models/er.py:20` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `models/ewc_on.py:38` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `models/fs_aug.py:91` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `models/joint.py:22` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `models/lwf.py:60` wd=absent:- :: `opt = Adam(self.module.regressor.parameters(), lr=self.args.lr)`
- Adam `models/magr.py:132` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`

## Surrey-UP-Lab/MERGETUNE  [adam_wd_unresolved]  (ICLR 2026)

- Adam `Dassl.ProGrad.pytorch/dassl/optim/optimizer.py:85` wd=expr:weight_decay :: `optimizer = torch.optim.Adam(`
- Adam `Dassl.ProGrad.pytorch/dassl/optim/optimizer.py:93` wd=expr:weight_decay :: `optimizer = torch.optim.Adam(`
- indirect `Dassl.ProGrad.pytorch/dassl/engine/trainer.py:421` build_optimizer :: `self.optim = build_optimizer(self.model, cfg.OPTIM)`
- indirect `Dassl.ProGrad.pytorch/dassl/engine/da/adda.py:53` build_optimizer :: `self.optim_c = build_optimizer(self.critic, cfg.OPTIM)`
- indirect `Dassl.ProGrad.pytorch/dassl/engine/da/dael.py:76` build_optimizer :: `self.optim_F = build_optimizer(self.F, cfg.OPTIM)`
- indirect `Dassl.ProGrad.pytorch/dassl/engine/da/dael.py:85` build_optimizer :: `self.optim_E = build_optimizer(self.E, cfg.OPTIM)`

## yan4xi1/HippoTune  [adam_indirect]  (ICLR 2026)

- Adam `models/coda_prompt.py:59` wd=absent:- :: `opt = torch.optim.Adam(**optimizer_arg)`
- config `models/config/bic.yaml` seq-cifar100.2000.optim_wd=0.0002
- optimizer setting `datasets/configs/seq-cifar100-224/second_order_ta.yaml` optimizer=adamw
- optimizer setting `datasets/configs/seq-cropdisease/second_order_ta.yaml` optimizer=adamw
- optimizer setting `models/config/attriclip.yaml` seq-cifar100-224.optimizer=sgd
- optimizer setting `models/config/ccic.yaml` default.optimizer=adam
- optimizer setting `models/config/coda_prompt.yaml` seq-cifar100-224.optimizer=adam
- optimizer setting `models/config/first_stage_starprompt.yaml` seq-eurosat-rgb.optimizer=sgd
- indirect `models/coda_prompt.py:49` get_optimizer :: `self.opt = self.get_optimizer()`
- indirect `models/coda_prompt.py:70` get_optimizer :: `self.opt = self.get_optimizer()`
- indirect `models/l2p.py:77` get_optimizer :: `self.opt = self.get_optimizer()`
- indirect `models/utils/continual_model.py:214` get_optimizer :: `self.opt = self.get_optimizer()`

## HXuSz11/BiCyc_ICLR2026  [adam_wd_variable]  (ICLR 2026)

- Adam `src/approach/mvgb.py:202` wd=literal:0 :: `optimizer = torch.optim.Adam(self.model.head.parameters(), lr=self.lr, weight_decay=0)`
- Adam `src/approach/sdc.py:90` wd=expr:self.wd :: `return torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)`
- argparse `src/main_incremental copy.py:86` --weight-decay default=0.0
- argparse `src/main_incremental.py:86` --weight-decay default=0.0
- script `scripts/cifar-10x10.sh` --weight-decay 0.0005
- script `scripts/cifar-20x5.sh` --weight-decay 0.0005
- script `scripts/tiny-10x20.sh` --weight-decay 0.0005
- script `scripts/tiny-20x10.sh` --weight-decay 0.0005
- indirect `src/approach/bicyc.py:426` get_optimizer :: `optimizer, lr_scheduler = self.get_optimizer(param_groups if self.pretrained else flat_params, t, self.wd)`

## AIGNLAI/EDGE  [adam_wd_variable]  (ICLR 2026)

- Adam `PILOT/models/coda_prompt.py:89` wd=expr:self.weight_decay :: `optimizer = optim.Adam(params, lr=self.init_lr, weight_decay=self.weight_decay)`
- Adam `PILOT/models/dualprompt.py:95` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `PILOT/models/ease.py:281` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `PILOT/models/l2p.py:95` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `PILOT/models/lae.py:88` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `PILOT/models/mos.py:131` wd=absent:- :: `optimizer = optim.Adam(`
- Adam `PILOT/models/tuna.py:155` wd=absent:- :: `optimizer = optim.Adam(`
- Adam `PyCIL/models/il2a.py:77` wd=expr:self.args['weight_decay'] :: `optimizer = torch.optim.Adam(self._network.parameters(), lr=self.args["lr"], weight_decay=self.args["weight_decay"])`
- Adam `PyCIL/models/pa2s.py:78` wd=expr:self.args['weight_decay'] :: `optimizer = torch.optim.Adam(self._network.parameters(), lr=self.args["lr"], weight_decay=self.args["weight_decay"])`
- Adam `PyCIL/models/ssre.py:108` wd=expr:self.args['weight_decay'] :: `optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self._network.parameters(`
- config `PILOT/exps/aper_aperpter.json` weight_decay=0.0005
- config `PILOT/exps/aper_aperpter_inr.json` weight_decay=0.005
- config `PILOT/exps/aper_finetune.json` weight_decay=0.05
- config `PILOT/exps/aper_finetune_inr.json` weight_decay=0.005
- config `PILOT/exps/aper_ssf.json` weight_decay=0.0005
- config `PILOT/exps/aper_ssf_inr.json` weight_decay=0.0005
- optimizer setting `PILOT/exps/aper_aperpter.json` optimizer=sgd
- optimizer setting `PILOT/exps/aper_aperpter_inr.json` optimizer=sgd
- optimizer setting `PILOT/exps/aper_finetune.json` optimizer=sgd
- optimizer setting `PILOT/exps/aper_finetune_inr.json` optimizer=sgd
- optimizer setting `PILOT/exps/aper_ssf.json` optimizer=sgd
- optimizer setting `PILOT/exps/aper_ssf_inr.json` optimizer=sgd
- indirect `PILOT/models/coda_prompt.py:71` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `PILOT/models/dualprompt.py:75` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `PILOT/models/dualprompt.py:82` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `PILOT/models/ease.py:257` get_optimizer :: `optimizer = self.get_optimizer(lr=self.args["init_lr"])`

## yaoyz96/low-rank-cl  [adam_wd_variable]  (ICLR 2026)

- Adam `methods/base.py:95` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- config `configs/baseline/imagenet-r.json` weight_decay=0.005
- config `configs/cllora/cifar100.json` weight_decay=0.0001
- config `configs/cllora/imagenet-a.json` weight_decay=0.005
- config `configs/cllora/imagenet-r.json` weight_decay=0.0005
- config `configs/ewclora/imagenet-r.json` weight_decay=0.005
- optimizer setting `configs/baseline/cifar100.json` optimizer=adam
- optimizer setting `configs/baseline/domain.json` optimizer=adam
- optimizer setting `configs/baseline/imagenet-a.json` optimizer=adam
- optimizer setting `configs/baseline/imagenet-r.json` optimizer=adam
- optimizer setting `configs/cllora/cifar100.json` optimizer=sgd
- optimizer setting `configs/cllora/imagenet-a.json` optimizer=sgd
- indirect `methods/base.py:143` build_optimizer :: `optimizer, scheduler = self.build_optimizer(self.network.parameters())`
- indirect `methods/baseline.py:43` build_optimizer :: `optimizer, scheduler = self.build_optimizer(network_params)`
- indirect `methods/ewclora.py:67` build_optimizer :: `optimizer, scheduler = self.build_optimizer(network_params)`
- indirect `methods/inflora.py:100` build_optimizer :: `optimizer, scheduler = self.build_optimizer(self.network.parameters())`

## liaoweiduo/CompSLOT  [adam_wd_variable]  (ICLR 2026)

- Adam `models/ease.py:284` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/slot_learner.py:139` wd=expr:self.weight_decay :: `optimizer = optim.Adam(params, lr=lr, weight_decay=self.weight_decay)`
- config `exps/aper_aperpter_cgqa.json` weight_decay=0.005
- config `exps/aper_aperpter_cobj.json` weight_decay=0.005
- config `exps/aper_aperpter_compslot_cgqa.json` weight_decay=0.005
- config `exps/aper_aperpter_compslot_cobj.json` weight_decay=0.005
- config `exps/cofima_cgqa.json` weight_decay=0.0005
- config `exps/cofima_cobj.json` weight_decay=0.0005
- optimizer setting `exps/aper_aperpter_cgqa.json` optimizer=sgd
- optimizer setting `exps/aper_aperpter_cobj.json` optimizer=sgd
- optimizer setting `exps/aper_aperpter_compslot_cgqa.json` optimizer=sgd
- optimizer setting `exps/aper_aperpter_compslot_cobj.json` optimizer=sgd
- optimizer setting `exps/ease_cgqa.json` optimizer=sgd
- optimizer setting `exps/ease_cobj.json` optimizer=sgd
- indirect `models/ease.py:260` get_optimizer :: `optimizer = self.get_optimizer(lr=self.args["init_lr"])`
- indirect `models/ease.py:270` get_optimizer :: `optimizer = self.get_optimizer(lr=self.args["later_lr"])`
- indirect `models/slot_learner.py:117` get_optimizer :: `optimizer = self.get_optimizer()`

## kellian-cottart/active-continual-learning-bayesianbinn  [adam_indirect]  (ICML 2026)

- config `configurations/appendix-openloris-standardized/synapticMetaplasticity.json` optimizer_params.weight_decay=8e-12
- config `configurations/appendix-pmnist-1000tasks-2000neurons/steadam.json` optimizer_params.weight_decay=9.7e-05
- config `configurations/appendix-pmnist-1000tasks-2000neurons/synapticMetaplasticity.json` optimizer_params.weight_decay=1.46e-06
- config `configurations/appendix-pmnist-100tasks-activation/synapticMetaplasticity-gate.json` optimizer_params.weight_decay=7.8e-06
- config `configurations/appendix-pmnist-100tasks-activation/synapticMetaplasticity-sign.json` optimizer_params.weight_decay=2.9e-09
- config `configurations/appendix-pmnist-1task-activation/synapticMetaplasticity-gate.json` optimizer_params.weight_decay=2.2e-06
- optimizer setting `configurations/appendix-convolution/bimu-best-results-cifar.json` optimizer=bimu
- optimizer setting `configurations/appendix-convolution/bimu-mnist.json` optimizer=bimu
- optimizer setting `configurations/appendix-convolution/bimu.json` optimizer=bimu
- optimizer setting `configurations/appendix-convolution/cnn.json` optimizer=adam
- optimizer setting `configurations/appendix-openloris-al-backwards/variation-ratio-s=2-t=05-b=1.json` optimizer=bimu
- optimizer setting `configurations/appendix-openloris-al-backwards/variation-ratio-s=2-t=05-b=2.json` optimizer=bimu

## byzhaoAI/VILA  [adam_wd_variable]  (ICML 2026)

- Adam `models/coda_prompt.py:89` wd=expr:self.weight_decay :: `optimizer = optim.Adam(params, lr=self.init_lr, weight_decay=self.weight_decay)`
- Adam `models/dualprompt.py:95` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/ease.py:281` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/l2p.py:95` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/lae.py:88` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/mos.py:131` wd=absent:- :: `optimizer = optim.Adam(`
- Adam `models/tuna.py:155` wd=absent:- :: `optimizer = optim.Adam(`
- config `exps/aper_aperpter.json` weight_decay=0.0005
- config `exps/aper_aperpter_inr.json` weight_decay=0.005
- config `exps/aper_finetune.json` weight_decay=0.05
- config `exps/aper_finetune_inr.json` weight_decay=0.005
- config `exps/aper_ssf.json` weight_decay=0.0005
- config `exps/aper_ssf_inr.json` weight_decay=0.0005
- optimizer setting `exps/aper_aperpter.json` optimizer=sgd
- optimizer setting `exps/aper_aperpter_inr.json` optimizer=sgd
- optimizer setting `exps/aper_finetune.json` optimizer=sgd
- optimizer setting `exps/aper_finetune_inr.json` optimizer=sgd
- optimizer setting `exps/aper_ssf.json` optimizer=sgd
- optimizer setting `exps/aper_ssf_inr.json` optimizer=sgd
- indirect `models/coda_prompt.py:71` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/dualprompt.py:75` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/dualprompt.py:82` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/ease.py:257` get_optimizer :: `optimizer = self.get_optimizer(lr=self.args["init_lr"])`

## yhyet/HC_SOINN  [adam_wd_variable]  (ICML 2026)

- Adam `models/cllora.py:444` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/coda_prompt.py:699` wd=expr:self.weight_decay :: `optimizer = optim.Adam(params, lr=self.init_lr, weight_decay=self.weight_decay)`
- Adam `models/dualprompt.py:229` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/ease.py:342` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/l2p.py:95` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/lae.py:88` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/mos.py:131` wd=absent:- :: `optimizer = optim.Adam(`
- Adam `models/tuna.py:155` wd=absent:- :: `optimizer = optim.Adam(`
- config `exps/aper_adapter/aper_adapter.json` weight_decay=0.0005
- config `exps/aper_adapter/aper_adapter_cub.json` weight_decay=0.0005
- config `exps/aper_adapter/aper_adapter_hc_soinn.json` weight_decay=0.0005
- config `exps/aper_adapter/aper_adapter_hc_soinn_cub.json` weight_decay=0.0005
- config `exps/aper_adapter/aper_adapter_hc_soinn_inr.json` weight_decay=0.005
- config `exps/aper_adapter/aper_adapter_inr.json` weight_decay=0.005
- optimizer setting `exps/aper_adapter/aper_adapter.json` optimizer=sgd
- optimizer setting `exps/aper_adapter/aper_adapter_cub.json` optimizer=sgd
- optimizer setting `exps/aper_adapter/aper_adapter_hc_soinn.json` optimizer=sgd
- optimizer setting `exps/aper_adapter/aper_adapter_hc_soinn_cub.json` optimizer=sgd
- optimizer setting `exps/aper_adapter/aper_adapter_hc_soinn_inr.json` optimizer=sgd
- optimizer setting `exps/aper_adapter/aper_adapter_inr.json` optimizer=sgd
- indirect `models/cllora.py:419` get_optimizer :: `optimizer = self.get_optimizer(lr=self.args["init_lr"])`
- indirect `models/cllora.py:429` get_optimizer :: `optimizer = self.get_optimizer(lr=self.args["later_lr"])`
- indirect `models/coda_prompt.py:322` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/dualprompt.py:203` get_optimizer :: `optimizer = self.get_optimizer()`

## AnAppleCore/CE4L  [adam_wd_variable]  (ICML 2026)

- Adam `action_anticipation_planning_benchmark/anticipation_continual_main.py:388` wd=absent:- :: `base_main.l2p_optimizer = torch.optim.Adam(l2p_pool.parameters(), lr=float(getattr(args, "lr", 1e-4)))`
- Adam `action_anticipation_planning_benchmark/anticipation_continual_main.py:422` wd=expr:args.weight_decay :: `optimizer = torch.optim.Adam(model.parameters(), args.lr, weight_decay=args.weight_decay)`
- Adam `action_anticipation_planning_benchmark/anticipation_continual_main.py:636` wd=absent:- :: `base_main.vista_adapter_optimizer = torch.optim.Adam(`
- Adam `action_anticipation_planning_benchmark/anticipation_joint_fair_main.py:190` wd=expr:args.weight_decay :: `optimizer = torch.optim.Adam(model.parameters(), args.lr, weight_decay=args.weight_decay)`
- Adam `action_anticipation_planning_benchmark/anticipation_main.py:323` wd=expr:args.weight_decay :: `optimizer = torch.optim.Adam(model.parameters(),`
- Adam `action_anticipation_planning_benchmark/planning_continual_main.py:379` wd=absent:- :: `base.l2p_optimizer = torch.optim.Adam(l2p_pool.parameters(), lr=float(getattr(args, "lr", 1e-4)))`
- Adam `action_anticipation_planning_benchmark/planning_continual_main.py:413` wd=expr:args.weight_decay :: `optimizer = torch.optim.Adam(model.parameters(), args.lr, weight_decay=args.weight_decay)`
- Adam `action_anticipation_planning_benchmark/planning_continual_main.py:601` wd=absent:- :: `base.vista_adapter_optimizer = torch.optim.Adam(`
- Adam `action_anticipation_planning_benchmark/planning_joint_fair_main.py:174` wd=expr:args.weight_decay :: `optimizer = torch.optim.Adam(model.parameters(), args.lr, weight_decay=args.weight_decay)`
- Adam `action_anticipation_planning_benchmark/planning_main.py:249` wd=expr:args.weight_decay :: `optimizer = torch.optim.Adam(model.parameters(),`
- argparse `action_anticipation_planning_benchmark/anticipation_opts.py:87` --weight_decay default=0.0001
- argparse `action_anticipation_planning_benchmark/anticipation_opts.py:87` --wd default=0.0001
- argparse `action_anticipation_planning_benchmark/plannnig_opts.py:87` --weight_decay default=0.0001
- argparse `action_anticipation_planning_benchmark/plannnig_opts.py:87` --wd default=0.0001
- config `association_benchmark/configs/continual_default.yml` train.optimizer.wd=0.01
- config `association_benchmark/configs/continual_default_fixbcb.yml` train.optimizer.wd=0.01
- config `association_benchmark/configs/continual_default_fixbcb_ep10.yml` train.optimizer.wd=0.01
- config `association_benchmark/configs/our_default.yml` train.optimizer.wd=0.01
- config `association_benchmark/configs/reproduce_default.yml` train.optimizer.wd=0.01
- config `association_benchmark/configs/reproduce_default_fixbcb.yml` train.optimizer.wd=0.01
- optimizer setting `action_anticipation_planning_benchmark/configs/anticipation_noun_ego_ego_continual.yml` optimizer=SGD
- optimizer setting `action_anticipation_planning_benchmark/configs/anticipation_noun_ego_ego_continual_derpp.yml` optimizer=SGD
- optimizer setting `action_anticipation_planning_benchmark/configs/anticipation_noun_ego_ego_continual_derpp_br0p1_rr0p1.yml` optimizer=SGD
- optimizer setting `action_anticipation_planning_benchmark/configs/anticipation_noun_ego_ego_continual_er.yml` optimizer=SGD
- optimizer setting `action_anticipation_planning_benchmark/configs/anticipation_noun_ego_ego_continual_er_br0p1_rr0p1.yml` optimizer=SGD
- optimizer setting `action_anticipation_planning_benchmark/configs/anticipation_noun_ego_ego_joint_fair.yml` optimizer=SGD
- indirect `association_benchmark/continual_main.py:374` build_optimizer :: `optimizer = build_optimizer(cfg.train, model, criterion)`
- indirect `association_benchmark/joint_fair_main.py:121` build_optimizer :: `optimizer = build_optimizer(cfg.train, model, criterion)`
- indirect `association_benchmark/main.py:221` build_optimizer :: `optimizer = build_optimizer(cfg.train, model, criterion)`

## prinshul/JASCL  [adam_wd_literal]  (ICML 2026)

- Adam `Detection/tests/test_engine/test_hooks/test_mean_teacher_hook.py:119` wd=absent:- :: `torch.optim.Adam(ToyModel().parameters())),`
- Adam `Detection/tests/test_engine/test_runner/test_loops.py:108` wd=absent:- :: `torch.optim.Adam(ToyModel().parameters())),`
- Adam `Semi-Supervised_Natural-FoSSIL/base/vanilla_deeplab_final/main_FT2_flexible_new.py:228` wd=literal:0.0001 :: `optimizer = Adam(finetune_params, 5e-4, (0.9, 0.999),`
- Adam `Semi-Supervised_Natural-FoSSIL/base/vanilla_deeplab_final/main_FT2_flexible_new.py:232` wd=literal:0.0001 :: `optimizer = Adam(model.module.decoder_new.parameters(), 5e-4, (0.9, 0.999),`
- Adam `Semi-Supervised_Natural-FoSSIL/base/vanilla_deeplab_final/main_ftp1_enc_newbn.py:237` wd=literal:0.0001 :: `optimizer = Adam(finetune_params, 5e-4, (0.9, 0.999),`
- Adam `Semi-Supervised_Natural-FoSSIL/base/vanilla_deeplab_final/main_ftp1_enc_newbn.py:241` wd=literal:0.0001 :: `optimizer = Adam(model.module.decoder_new.parameters(), 5e-4, (0.9, 0.999),`
- Adam `Semi-Supervised_Natural-FoSSIL/base/vanilla_deeplab_final/train_step1.py:212` wd=literal:4e-05 :: `optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=4e-5)`
- Adam `Semi-Supervised_Natural-FoSSIL/base/vanilla_deeplab_final/train_step2.py:197` wd=literal:4e-05 :: `optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=4e-5)`
- Adam `Semi-Supervised_Natural-FoSSIL/base/vanilla_deeplab_final/train_step3.py:231` wd=literal:4e-05 :: `optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=4e-5)`
- Adam `Semi-Supervised_Natural-FoSSIL/inc/deeplab_gaps_meanT/diverse_samples.py:211` wd=literal:4e-05 :: `optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=4e-5)`
- argparse `Med_FoSSIL-Disjoint/base/codu_run/codu/argparser.py:116` --weight_decay default=0.0001
- argparse `Med_FoSSIL-Disjoint/inc/codu_perturbation/codu/argparser.py:116` --weight_decay default=0.0001
- argparse `Med_FoSSIL-Mixed/base/Medformer_base/argparser.py:116` --weight_decay default=0.0001
- argparse `Med_FoSSIL-Mixed/inc/Medformer_inc/argparser.py:116` --weight_decay default=0.0001
- argparse `Med_Semi-Supervised-FoSSIL/base/Medformer_base/argparser.py:116` --weight_decay default=0.0001
- argparse `Med_Semi-Supervised-FoSSIL/inc/Medformer_inc/argparser.py:116` --weight_decay default=0.0001

## wxr99/HALO_ICML26  [adam_wd_variable]  (ICML 2026)

- Adam `main.py:277` wd=expr:wd :: `optimizer = optim.Adam(trainable_params, lr=lr, weight_decay=wd)`
- config `config/aliasing/cifar/clip/cifar_baseline.yaml` weight_decay=0.0001
- config `config/aliasing/cifar/resnet/online/cifar_analytic.yaml` weight_decay=0.0001
- config `config/aliasing/cifar/resnet/online/cifar_baseline.yaml` weight_decay=0.0001
- config `config/aliasing/cifar/resnet/online/cifar_cbrs.yaml` weight_decay=0.0001
- config `config/aliasing/cifar/resnet/online/cifar_clib.yaml` weight_decay=0.0001
- config `config/aliasing/cifar/resnet/online/cifar_er.yaml` weight_decay=0.0001
- optimizer setting `config/aliasing/cifar/clip/cifar_baseline.yaml` optimizer=Adam
- optimizer setting `config/aliasing/cifar/resnet/online/cifar_analytic.yaml` optimizer=Adam
- optimizer setting `config/aliasing/cifar/resnet/online/cifar_baseline.yaml` optimizer=Adam
- optimizer setting `config/aliasing/cifar/resnet/online/cifar_cbrs.yaml` optimizer=Adam
- optimizer setting `config/aliasing/cifar/resnet/online/cifar_clib.yaml` optimizer=Adam
- optimizer setting `config/aliasing/cifar/resnet/online/cifar_er.yaml` optimizer=Adam

## YaqianZhang/long-term-short-term  [adam_wd_variable]  (ICML 2026)

- Adam `utils/setup_elements.py:161` wd=expr:wd :: `optim = torch.optim.Adam(model.parameters(),`
- argparse `utils/argparser/argparser_basic.py:59` --weight_decay default=0
- config `config/general_1.yml` parameters.weight_decay=0.0001
- config `config/general_17.yml` parameters.weight_decay=0.0001
- config `config/general_1_aug.yml` parameters.weight_decay=0.0001
- config `config/general_1_aug_cifar10.yml` parameters.weight_decay=0.0001
- config `config/general_1_aug_seed2.yml` parameters.weight_decay=0.0001
- config `config/general_1_aug_seed3.yml` parameters.weight_decay=0.0001
- optimizer setting `config/general.yml` parameters.optimizer=SGD
- optimizer setting `config/general_1.yml` parameters.optimizer=SGD
- optimizer setting `config/general_17.yml` parameters.optimizer=SGD
- optimizer setting `config/general_1_aug.yml` parameters.optimizer=SGD
- optimizer setting `config/general_1_aug_cifar10.yml` parameters.optimizer=SGD
- optimizer setting `config/general_1_aug_seed2.yml` parameters.optimizer=SGD
- indirect `models/ndpm/component.py:66` build_optimizer :: `self.optimizer = self.build_optimizer(`
- indirect `models/ndpm/component.py:90` build_optimizer :: `self.optimizer = self.build_optimizer(`
- indirect `models/ndpm/component.py:49` getattr(optim) :: `return getattr(torch.optim, optim_config['type'])(`
- indirect `models/ndpm/component.py:54` getattr(optim) :: `return getattr(torch.optim.lr_scheduler, lr_config['type'])(`

## HHHLF/LoDA_ICML2026  [adam_wd_variable]  (ICML 2026)

- Adam `methods/dlora.py:174` wd=expr:self.init_weight_decay :: `optimizer = optim.Adam(params=param_groups,weight_decay=self.init_weight_decay, betas=(0.9,0.999))`
- Adam `methods/dlora.py:185` wd=expr:self.weight_decay :: `optimizer = optim.Adam(params=param_groups,weight_decay=self.weight_decay, betas=(0.9,0.999))`
- config `exps/dlora/cars.json` weight_decay=0.0005
- config `exps/dlora/cifar10.json` weight_decay=0.0005
- config `exps/dlora/cub10.json` weight_decay=0.0005
- config `exps/dlora/imga10.json` weight_decay=0.0005
- optimizer setting `exps/dlora/cars.json` optim=sgd
- optimizer setting `exps/dlora/cifar10.json` optim=sgd
- optimizer setting `exps/dlora/cub10.json` optim=sgd
- optimizer setting `exps/dlora/imga10.json` optim=sgd
- optimizer setting `exps/dlora/imgr10.json` optim=sgd
- optimizer setting `exps/dlora/imgr5.json` optim=sgd

## ydn3229/DCFCL  [adam_wd_variable]  (NeurIPS 2025)

- Adam `FLAlgorithms/additional/model.py:67` wd=expr:weight_decay :: `self.alpha_optimizer = optim.Adam(`
- Adam `FLAlgorithms/additional/model.py:71` wd=expr:weight_decay :: `self.classifier_optimizer = optim.Adam(`
- Adam `FLAlgorithms/additional/model.py:77` wd=expr:weight_decay :: `self.classifier_fb_optimizer = optim.Adam(`
- argparse `main.py:82` --weight_decay default=0.001

## wei-cheng777/HRM-PET  [adam_indirect]  (NeurIPS 2025)

- argparse `configs/cifar100_hideprompt_5e.py:27` --weight-decay default=0.0
- argparse `configs/cifar100_hideprompt_5e.py:144` --weight_decay default=0.0005
- argparse `configs/cifar100_lora.py:21` --weight-decay default=0.0
- argparse `configs/cifar100_lora.py:40` --weight_decay default=0.0005
- argparse `configs/five_datasets_hideprompt_5e.py:21` --weight-decay default=0.0
- argparse `configs/five_datasets_hideprompt_5e.py:40` --weight_decay default=0.0005
- indirect `fsl.py:101` create_optimizer :: `optimizer = create_optimizer(args, model_without_ddp)`
- indirect `fsl.py:124` create_optimizer :: `optimizer = create_optimizer(args, network_params)`
- indirect `engines/hide_tii_engine.py:222` create_optimizer :: `optimizer = create_optimizer(args, model)`
- indirect `engines/hrm_lora_wtp_and_tap_engine.py:440` create_optimizer :: `optimizer = create_optimizer(args, model)`

## CL-Coder236/LMSRR  [adam_wd_unresolved]  (NeurIPS 2025)

- Adam `models/dap.py:65` wd=expr:self.args.optim_wd :: `opt = torch.optim.Adam(_param_groups, lr=self.args.lr, weight_decay=self.args.optim_wd, betas=(0.9, 0.9), amsgrad=True)`
- indirect `models/dap.py:59` get_optimizer :: `self.opt = self.get_optimizer()`
- indirect `models/dap.py:84` get_optimizer :: `self.opt = self.get_optimizer()`
- indirect `models/lmsrr.py:29` get_optimizer :: `self.opt = self.get_optimizer()`
- indirect `models/utils/continual_model.py:217` get_optimizer :: `self.opt = self.get_optimizer()`

## yrluestc/NeurIPS2025-LEAR  [adam_indirect]  (NeurIPS 2025)

- config `models/config/bic.yaml` seq-cifar100.2000.optim_wd=0.0002
- optimizer setting `models/config/attriclip.yaml` seq-cifar100-224.optimizer=sgd
- optimizer setting `models/config/ccic.yaml` default.optimizer=adam
- optimizer setting `models/config/coda_prompt.yaml` seq-cifar100-224.optimizer=adam
- optimizer setting `models/config/first_stage_starprompt.yaml` seq-eurosat-rgb.optimizer=sgd
- optimizer setting `models/config/rpc.yaml` seq-cifar10.100.optimizer=adam
- optimizer setting `models/config/second_stage_starprompt.yaml` seq-eurosat-rgb.optimizer=adam
- indirect `models/LEAR.py:163` get_optimizer :: `self.opt = self.get_optimizer()`
- indirect `models/utils/continual_model.py:214` get_optimizer :: `self.opt = self.get_optimizer()`
- indirect `models/utils/continual_model.py:437` get_optimizer :: `self.opt = self.get_optimizer()`
- indirect `models/utils/continual_model.py:288` getattr(optim) :: `opt = getattr(optim, supported_optims[self.args.optimizer.lower()])(params, lr=lr,`

## ASCIIJK/MiN-NeurIPS2025  [adam_wd_variable]  (NeurIPS 2025)

- Adam `MiN/utils/training_tool.py:15` wd=expr:weight_decay :: `optimizer = optim.Adam(`
- config `MiN/configs/model_configs/MiN-cifar-10steps.json` weight_decay=0.0005
- config `MiN/configs/model_configs/MiN-cub-10steps.json` weight_decay=0.0005
- config `MiN/configs/model_configs/MiN-food-10steps.json` weight_decay=0.0005
- config `MiN/configs/model_configs/MiN-inr-10steps.json` weight_decay=0.0005
- config `MiN/configs/model_configs/MiN-omni-10steps.json` weight_decay=0.0005
- optimizer setting `MiN/configs/model_configs/MiN-cifar-10steps.json` optimizer_type=sgd
- optimizer setting `MiN/configs/model_configs/MiN-cub-10steps.json` optimizer_type=sgd
- optimizer setting `MiN/configs/model_configs/MiN-food-10steps.json` optimizer_type=sgd
- optimizer setting `MiN/configs/model_configs/MiN-inr-10steps.json` optimizer_type=sgd
- optimizer setting `MiN/configs/model_configs/MiN-omni-10steps.json` optimizer_type=sgd
- indirect `MiN/models/MiN.py:258` get_optimizer :: `optimizer = get_optimizer(self.args['optimizer_type'], params, lr, weight_decay)`

## tanganke/opcm  [adam_wd_variable]  (NeurIPS 2025)

- Adam `fusion_bench/method/adamerging/layer_wise_adamerging.py:209` wd=absent:- :: `optimizer = torch.optim.Adam([module.merge_weight], lr=self.config.lr)`
- Adam `fusion_bench/method/adamerging/llama_adamerging.py:236` wd=absent:- :: `optimizer = torch.optim.Adam(`
- Adam `fusion_bench/method/adamerging/task_wise_adamerging.py:135` wd=absent:- :: `optimizer = torch.optim.Adam([module.merge_weight], lr=self.config.lr)`
- Adam `fusion_bench/method/classification/clip_finetune.py:259` wd=expr:config.weight_decay :: `optimizer = torch.optim.Adam(`
- Adam `fusion_bench/method/classification/continual_clip_finetune.py:284` wd=expr:self.weight_decay :: `optimizer = torch.optim.Adam(`
- Adam `fusion_bench/method/concrete_subspace/clip_concrete_adamerging.py:225` wd=absent:- :: `optimizer = torch.optim.Adam(`
- Adam `fusion_bench/method/concrete_subspace/clip_concrete_adamerging.py:499` wd=absent:- :: `optimizer = torch.optim.Adam(`
- Adam `fusion_bench/method/concrete_subspace/clip_concrete_adamerging.py:112` wd=absent:- :: `base_optimizer = torch.optim.Adam(`
- Adam `fusion_bench/method/concrete_subspace/clip_concrete_adamerging.py:115` wd=absent:- :: `optimizer = torch.optim.Adam(mask_model.parameters(), lr=self.config.lr)`
- Adam `fusion_bench/method/concrete_subspace/clip_concrete_adamerging.py:386` wd=absent:- :: `base_optimizer = torch.optim.Adam(`
- config `config/method/lm_finetune/bradley_terry_rm.yaml` optimizer.weight_decay=0.01
- config `config/method/lm_finetune/fullfinetune_sft.yaml` optimizer.weight_decay=0.01
- config `config/method/lm_finetune/peftfinetune_sft.yaml` optimizer.weight_decay=0.01
- optimizer setting `config/method/adamerging.yaml` optimizer=adam
- optimizer setting `config/method/adamerging/clip.yaml` optimizer=adam
- optimizer setting `config/method/adamerging/layer_wise_flan_t5.yaml` optimizer.type=torch.optim.Adam
- optimizer setting `config/method/adamerging/layer_wise_gpt2.yaml` optimizer.type=torch.optim.Adam
- optimizer setting `config/method/adamerging/llama_sft.yaml` optimizer=adam
- optimizer setting `config/method/concrete_subspace/clip_concrete_layer_wise_adamerging.yaml` optimizer=adam

## ENJOY-Yin-jiong/PHP  [adam_wd_literal]  (ICCV 2025)

- Adam `methods/learner.py:265` wd=literal:1e-05 :: `optimizer = optim.Adam(filter(lambda p: p.requires_grad, self._network.parameters()), self.init_lr, weight_decay=1e-5)`
- Adam `methods/learner.py:274` wd=literal:1e-05 :: `optimizer = optim.Adam(filter(lambda p: p.requires_grad, self._network.parameters()), self.lrate, weight_decay=1e-5)`
- config `configs/ave_llp_avqa.json` weight_decay=0.0002

## RAIAN08/FG-OrIU  [adam_wd_variable]  (ICCV 2025)

- Adam `dip/dip_demo_image.ipynb:291` wd=absent:- :: `optimizer = optim.Adam(autoencoder.parameters(), lr=0.001)`
- Adam `train/train_own_forget_cl.py:1141` wd=expr:args.sgda_weight_decay :: `OPTIMIZER = optim.Adam(`
- Adam `train/train_own_forget_cl_open.py:759` wd=expr:args.sgda_weight_decay :: `OPTIMIZER = optim.Adam(`
- argparse `train/backbone_forget_main.py:101` --weight-decay default=0.05
- argparse `train/train_own.py:98` --weight-decay default=0.05
- argparse `train/train_own_forget.py:106` --weight-decay default=0.05
- argparse `train/train_own_forget.py:247` --l2 default=None
- argparse `train/train_own_forget_open.py:104` --weight-decay default=0.05
- argparse `train/train_own_forget_open.py:238` --l2 default=None
- indirect `train/backbone_forget_main.py:573` create_optimizer :: `OPTIMIZER = create_optimizer(args, BACKBONE)`
- indirect `train/train_own.py:364` create_optimizer :: `OPTIMIZER = create_optimizer(args, BACKBONE)`
- indirect `train/train_own_forget.py:597` create_optimizer :: `OPTIMIZER = create_optimizer(args, BACKBONE)`
- indirect `train/train_own_forget_cl.py:1067` create_optimizer :: `OPTIMIZER = create_optimizer(`

## zyzhang11/DGAR  [adam_wd_literal]  (ACL 2025)

- Adam `src/main.py:389` wd=literal:1e-05 :: `optimizer = torch.optim.Adam(`
- Adam `src/main.py:391` wd=literal:1e-05 :: `optimizer_diffu = torch.optim.Adam(`

## wxr99/Cut-Replay  [adam_wd_variable]  (ICML 2025)

- Adam `map_eval.py:224` wd=literal:0 :: `self.optimizer = torch.optim.Adam(params=parameters, lr=self.lr, weight_decay=0)  # true wd, filter_bias_and_bn`
- Adam `map_eval.py:336` wd=expr:self.weight_decay :: `optimizer = torch.optim.Adam(self.model_without_ddp.head.fc.parameters(), lr=self.lr,`
- Adam `CUTER/MultiLabelIncremental_KRT.py:241` wd=expr:self.weight_decay :: `optimizer = torch.optim.Adam(self.model_without_ddp.head.parameters(), lr=self.lr/2,`
- Adam `CUTER/MultiLabelIncremental_base.py:416` wd=expr:self.weight_decay :: `optimizer = torch.optim.Adam(self.model_without_ddp.head.fc.parameters(), lr=self.lr,`
- Adam `CUTER/MultiLabelIncremental_cuter.py:401` wd=literal:0 :: `self.optimizer = torch.optim.Adam(params=parameters, lr=self.lr, weight_decay=0)  # true wd, filter_bias_and_bn`
- Adam `CUTER/MultiLabelIncremental_cuter.py:558` wd=expr:self.weight_decay :: `optimizer = torch.optim.Adam(self.model_without_ddp.head.fc.parameters(), lr=self.lr,`
- Adam `CUTER/MultiLabelIncremental_er.py:276` wd=literal:0 :: `self.optimizer = torch.optim.Adam(params=parameters, lr=self.lr, weight_decay=0)  # true wd, filter_bias_and_bn`
- Adam `CUTER/MultiLabelIncremental_er.py:433` wd=expr:self.weight_decay :: `optimizer = torch.optim.Adam(self.model_without_ddp.head.fc.parameters(), lr=self.lr,`
- Adam `CUTER/MultiLabelIncremental_ocdm.py:296` wd=literal:0 :: `self.optimizer = torch.optim.Adam(params=parameters, lr=self.lr, weight_decay=0)  # true wd, filter_bias_and_bn`
- Adam `CUTER/MultiLabelIncremental_ocdm.py:453` wd=expr:self.weight_decay :: `optimizer = torch.optim.Adam(self.model_without_ddp.head.fc.parameters(), lr=self.lr,`
- config `configs/baseline/multi_resnet_base_coco.yaml` weight_decay=0.0001
- config `configs/baseline/multi_resnet_base_nuswide.yaml` weight_decay=0.0001
- config `configs/baseline/multi_resnet_base_voc.yaml` weight_decay=0.0001
- config `configs/baseline/multi_vitb_base_coco.yaml` weight_decay=0.0001
- config `configs/baseline/multi_vitb_base_voc.yaml` weight_decay=0.0001
- config `configs/baseline/multi_vits_base_coco.yaml` weight_decay=0.0001

## zhenyatian/ILPC  [adam_wd_variable]  (CVPR 2025)

- Adam `models/memo.py:147` wd=expr:self.args['init_weight_decay'] :: `optimizer = torch.optim.Adam(`
- Adam `models/memo.py:191` wd=expr:self.args['weight_decay'] :: `optimizer = torch.optim.Adam(`
- Adam `utils/inc_net.py:344` wd=absent:- :: `optimizer = optim.Adam([x], lr=1e-1)`
- argparse `main_memo.py:58` --weight_decay default=0.0002

## JiangpengHe/CL-LoRA  [adam_wd_variable]  (CVPR 2025)

- Adam `models/cllora.py:289` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- config `exps/cifar.json` weight_decay=0.0001
- config `exps/ina.json` weight_decay=0.005
- config `exps/inr.json` weight_decay=0.0005
- config `exps/vtab.json` weight_decay=0.0001
- optimizer setting `exps/cifar.json` optimizer=sgd
- optimizer setting `exps/ina.json` optimizer=sgd
- optimizer setting `exps/inr.json` optimizer=sgd
- optimizer setting `exps/vtab.json` optimizer=sgd
- indirect `models/cllora.py:264` get_optimizer :: `optimizer = self.get_optimizer(lr=self.args["init_lr"])`
- indirect `models/cllora.py:274` get_optimizer :: `optimizer = self.get_optimizer(lr=self.args["later_lr"])`

## MyToumaKazusa/S6MOD  [adam_wd_literal]  (CVPR 2025)

- Adam `src/buffers/protobuf.py:58` wd=literal:1e-06 :: `optim = Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)`
- Adam `src/learners/baseline/base.py:161` wd=expr:self.params.weight_decay :: `optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params.learning_rate, betas=(0.9, 0.99), weight_decay=self.params.weight_decay)`
- Adam `src/learners/baseline/base.py:163` wd=expr:self.params.weight_decay :: `optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params.learning_rate, weight_decay=self.params.weight_decay)`
- Adam `src/learners/baseline/gsa.py:185` wd=expr:self.params.weight_decay :: `optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params.learning_rate, weight_decay=self.params.weight_decay)`
- Adam `src/learners/ccldc/baseccl.py:210` wd=expr:self.params.weight_decay :: `optimizer = torch.optim.Adam(self.model1.parameters(), lr=self.params.learning_rate, weight_decay=self.params.weight_decay)`
- Adam `src/learners/ccldc/baseccl.py:231` wd=expr:self.params.weight_decay :: `optimizer = torch.optim.Adam(self.model2.parameters(), lr=lr, weight_decay=self.params.weight_decay)`
- Adam `src/learners/ccldc/derppccl.py:59` wd=expr:self.params.weight_decay :: `optimizer = torch.optim.Adam(self.model2.parameters(), lr=self.params.learning_rate, weight_decay=self.params.weight_decay)`
- Adam `src/models/test.py:11` wd=absent:- :: `optimizer = optim.Adam(model.parameters(), lr=0.001)`
- Adam `src/utils/AdaIN/train.py:112` wd=absent:- :: `optimizer = torch.optim.Adam(network.decoder.parameters(), lr=args.lr)`
- argparse `config/parser.py:26` --weight-decay default=0
- argparse `config/parser.py:26` --wd default=0
- config `config/CVPR25/cifar10/ER,c10,m1000.yaml` weight_decay=0.0001
- config `config/CVPR25/cifar10/ER,c10,m500.yaml` weight_decay=0.0001
- config `config/CVPR25/cifar10/ERACE,c10,m500.yaml` weight_decay=0.0001
- config `config/CVPR25/cifar10/ONPRO,c10,m1000.yaml` weight_decay=0.0001
- config `config/CVPR25/cifar10/ONPRO,c10,m500.yaml` weight_decay=0.0001
- config `config/CVPR25/cifar10/ONPROCCLDC,c10,m1000.yaml` weight_decay=0.0001
- optimizer setting `config/CVPR25/cifar10/ER,c10,m1000.yaml` optim=AdamW
- optimizer setting `config/CVPR25/cifar10/ER,c10,m500.yaml` optim=AdamW
- optimizer setting `config/CVPR25/cifar10/ERACE,c10,m500.yaml` optim=AdamW
- optimizer setting `config/CVPR25/cifar10/OCM,c10,m1000.yaml` optim=AdamW
- optimizer setting `config/CVPR25/cifar10/OCM,c10,m500.yaml` optim=AdamW
- optimizer setting `config/CVPR25/cifar10/OCMCCLDC,c10,m1000.yaml` optim=AdamW
- indirect `src/models/dti/trainer.py:111` get_optimizer :: `self.optimizer = get_optimizer(optimizer_name)([`

## beautyremain/SUR-LID  [adam_wd_variable]  (CVPR 2025)

- Adam `training/train_CL.py:237` wd=expr:config['optimizer'][opt_name]['weight_decay'] :: `optimizer = optim.Adam(`
- Adam `training/detectors/CL_LID_effnb4.py:519` wd=expr:config['optimizer']['adam']['weight_decay'] :: `optimizer = optim.Adam(`
- config `training/config/detector/CL_LID_effnb4.yaml` optimizer.adam.weight_decay=0.0005
- config `training/config/detector/CL_LID_effnb4.yaml` optimizer.sgd.weight_decay=0.0005
- optimizer setting `training/config/detector/CL_LID_effnb4.yaml` optimizer.type=adam

## huiyiwang01/SEMA-CL  [adam_wd_variable]  (CVPR 2025)

- Adam `models/coda_prompt.py:89` wd=expr:self.weight_decay :: `optimizer = optim.Adam(params, lr=self.init_lr, weight_decay=self.weight_decay)`
- Adam `models/dualprompt.py:95` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/l2p.py:95` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- config `exps/sema_cifar.json` weight_decay=0.0005
- config `exps/sema_ina.json` weight_decay=0.0005
- config `exps/sema_inr_10task.json` weight_decay=0.0005
- config `exps/sema_inr_20tasks.json` weight_decay=0.0005
- config `exps/sema_inr_5task.json` weight_decay=0.0005
- config `exps/sema_vtab.json` weight_decay=0.0005
- optimizer setting `exps/sema_cifar.json` optimizer=sgd
- optimizer setting `exps/sema_ina.json` optimizer=sgd
- optimizer setting `exps/sema_inr_10task.json` optimizer=sgd
- optimizer setting `exps/sema_inr_20tasks.json` optimizer=sgd
- optimizer setting `exps/sema_inr_5task.json` optimizer=sgd
- optimizer setting `exps/sema_vtab.json` optimizer=sgd
- indirect `models/coda_prompt.py:71` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/dualprompt.py:75` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/dualprompt.py:82` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/l2p.py:75` get_optimizer :: `optimizer = self.get_optimizer()`

## tf63/ACMap  [adam_wd_variable]  (CVPR 2025)

- Adam `src/acmap/models/acmap.py:136` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- config `exps/cifar.yaml` exp.weight_decay=0.0005
- config `exps/cub.yaml` exp.weight_decay=0.0005
- config `exps/imagenet-a.yaml` exp.weight_decay=0.005
- config `exps/imagenet-r.yaml` exp.weight_decay=0.005
- config `exps/vtab.yaml` exp.weight_decay=0.005
- optimizer setting `exps/cifar.yaml` exp.optimizer=sgd
- optimizer setting `exps/cub.yaml` exp.optimizer=sgd
- optimizer setting `exps/imagenet-a.yaml` exp.optimizer=sgd
- optimizer setting `exps/imagenet-r.yaml` exp.optimizer=sgd
- optimizer setting `exps/vtab.yaml` exp.optimizer=sgd
- indirect `src/acmap/models/acmap.py:83` get_optimizer :: `optimizer = self.get_optimizer(lr=self.init_lr)`
- indirect `src/acmap/models/acmap.py:86` get_optimizer :: `optimizer = self.get_optimizer(lr=self.later_lr)`

## kx-wu/CVPR2025_AVQACL  [adam_wd_variable]  (CVPR 2025)

- Adam `model/split-avqa/AVQACL/train_incremental_ours.py:113` wd=expr:args.weight_decay :: `opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- argparse `model/split-avqa/AVQACL/train_incremental_ours.py:377` --weight_decay default=0.0001

## SkyOfBeginning/FedTA_CVPR2025  [adam_wd_literal]  (CVPR 2025)

- Adam `Models/Client_DF.py:126` wd=literal:0.001 :: `optimizer = torch.optim.Adam(self.vit.parameters(), lr=self.lr,weight_decay=1e-03)`
- Adam `Models/Client_DF.py:160` wd=literal:0.001 :: `optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-03)`
- Adam `Models/Client_DF.py:300` wd=literal:0.001 :: `optimizer = torch.optim.Adam(self.head.parameters(), lr=self.lr,weight_decay=1e-03)`
- Adam `Models/Client_DF.py:584` wd=literal:0.001 :: `optimizer = torch.optim.Adam(self.vit.parameters(), lr=self.lr,weight_decay=1e-03)`
- Adam `Models/Server_DF.py:540` wd=literal:0.001 :: `optimizer = torch.optim.Adam(my_result.parameters(), lr=self.lr, weight_decay=1e-03)`
- Adam `data/svhn_mnist_subset_spliter.py:449` wd=literal:0.001 :: `optimizer = torch.optim.Adam(self.feature_extractor.parameters(), lr=0.0001,weight_decay=1e-03)`
- Adam `data/svhn_mnist_subset_spliter.py:526` wd=literal:0.001 :: `optimizer = torch.optim.Adam(self.feature_extractor.parameters(), lr=0.0001, weight_decay=1e-03)`
- Adam `data/svhn_mnist_subset_spliter.py:578` wd=literal:0.001 :: `optimizer = torch.optim.Adam(self.feature_extractor.parameters(), lr=0.0001, weight_decay=1e-03)`
- argparse `config/cifar100_delay.py:20` --weight-decay default=0.0
- argparse `config/imagenet_r_delay.py:20` --weight-decay default=0.0

## HaoranChen/Adaptive-Retention-and-Correction-for-Continual-Learning  [adam_wd_variable]  (ICLR 2025)

- Adam `models/coda_prompt.py:95` wd=expr:self.weight_decay :: `optimizer = optim.Adam(params, lr=self.init_lr, weight_decay=self.weight_decay)`
- Adam `models/coda_prompt.py:210` wd=expr:self.weight_decay :: `optimizer = optim.Adam([`
- Adam `models/coda_prompt.py:215` wd=expr:self.weight_decay :: `optimizer = optim.Adam([`
- Adam `models/dualprompt.py:102` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/dualprompt.py:274` wd=expr:self.weight_decay :: `optimizer = optim.Adam([`
- Adam `models/dualprompt.py:280` wd=expr:self.weight_decay :: `optimizer = optim.Adam([`
- Adam `models/l2p.py:100` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/l2p.py:270` wd=expr:self.weight_decay :: `optimizer = optim.Adam([`
- Adam `models/l2p.py:275` wd=expr:self.weight_decay :: `optimizer = optim.Adam([`
- config `exps/der.json` weight_decay=0.0002
- config `exps/der_inr.json` weight_decay=0.0002
- config `exps/finetune.json` weight_decay=0.0002
- config `exps/finetune_inr.json` weight_decay=0.0002
- config `exps/icarl.json` weight_decay=0.0002
- config `exps/icarl_inr.json` weight_decay=0.0002
- optimizer setting `exps/coda_prompt.json` optimizer=adam
- optimizer setting `exps/coda_prompt_inr.json` optimizer=adam
- optimizer setting `exps/dualprompt.json` optimizer=adam
- optimizer setting `exps/dualprompt_inr.json` optimizer=adam
- optimizer setting `exps/l2p.json` optimizer=adam
- optimizer setting `exps/l2p_inr.json` optimizer=adam
- indirect `models/coda_prompt.py:77` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/dualprompt.py:82` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/dualprompt.py:89` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/l2p.py:79` get_optimizer :: `optimizer = self.get_optimizer()`

## RuilinTong/CSReL-Coreset-CL  [adam_wd_unresolved]  (ICLR 2025)

- Adam `test_procedure.py:66` wd=expr:weight_decay :: `opt = torch.optim.Adam(lr=lr, params=model.parameters(), weight_decay=weight_decay)`
- Adam `continual_learning/continual_runner.py:75` wd=absent:- :: `opt = torch.optim.Adam(lr=self.train_params['lr'], params=self.model.parameters())`
- Adam `continual_learning/online_er_runner.py:54` wd=absent:- :: `opt = torch.optim.Adam(lr=self.train_params['lr'], params=self.model.parameters())`
- Adam `continual_learning/online_rho_runner.py:54` wd=absent:- :: `opt = torch.optim.Adam(lr=self.train_params['lr'], params=self.model.parameters())`
- Adam `continual_learning/online_rho_runner_lode.py:74` wd=absent:- :: `opt = torch.optim.Adam(lr=self.train_params['lr'], params=self.model.parameters())`
- Adam `coreset_selection/train_methods_for_selection.py:31` wd=absent:- :: `opt = torch.optim.Adam(lr=train_params['lr'], params=model.parameters())`
- Adam `functions/train_methods.py:30` wd=expr:weight_decay :: `opt = torch.optim.Adam(lr=train_params['lr'], weight_decay=weight_decay, params=model.parameters())`
- argparse `test_procedure.py:342` --weight_decay default=None

## liangzu/tsvd  [adam_wd_variable]  (ICLR 2025)

- Adam `models/coda_prompt.py:121` wd=expr:self.weight_decay :: `optimizer = optim.Adam(params, lr=self.init_lr, weight_decay=self.weight_decay)`
- Adam `models/dualprompt.py:95` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/ease.py:331` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/l2p.py:125` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- config `exps/adam/adapter_cars.json` weight_decay=0.0005
- config `exps/adam/adapter_cddb.json` weight_decay=0.0005
- config `exps/adam/adapter_cifar.json` weight_decay=0.0005
- config `exps/adam/adapter_core50.json` weight_decay=0.0005
- config `exps/adam/adapter_cub.json` weight_decay=0.0005
- config `exps/adam/adapter_domainnet.json` weight_decay=0.0005
- optimizer setting `exps/adam/adapter_cars.json` optimizer=sgd
- optimizer setting `exps/adam/adapter_cddb.json` optimizer=sgd
- optimizer setting `exps/adam/adapter_cifar.json` optimizer=sgd
- optimizer setting `exps/adam/adapter_core50.json` optimizer=sgd
- optimizer setting `exps/adam/adapter_cub.json` optimizer=sgd
- optimizer setting `exps/adam/adapter_domainnet.json` optimizer=sgd
- indirect `models/coda_prompt.py:103` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/dualprompt.py:75` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/dualprompt.py:82` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/ease.py:307` get_optimizer :: `optimizer = self.get_optimizer(lr=self.args["init_lr"])`

## WuYichen-97/SD-Lora-CL  [adam_wd_variable]  (ICLR 2025)

- Adam `models/coda_prompt.py:89` wd=expr:self.weight_decay :: `optimizer = optim.Adam(params, lr=self.init_lr, weight_decay=self.weight_decay)`
- Adam `models/dualprompt.py:95` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/l2p.py:95` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- Adam `models/sdlora.py:142` wd=absent:- :: `optimizer = optim.Adam(`
- config `exps/adam_adapter.json` weight_decay=0.0005
- config `exps/adam_adapter_inr.json` weight_decay=0.005
- config `exps/adam_finetune.json` weight_decay=0.05
- config `exps/adam_finetune_inr.json` weight_decay=0.005
- config `exps/adam_ssf.json` weight_decay=0.0005
- config `exps/adam_ssf_inr.json` weight_decay=0.0005
- optimizer setting `exps/adam_adapter.json` optimizer=sgd
- optimizer setting `exps/adam_adapter_inr.json` optimizer=sgd
- optimizer setting `exps/adam_finetune.json` optimizer=sgd
- optimizer setting `exps/adam_finetune_inr.json` optimizer=sgd
- optimizer setting `exps/adam_ssf.json` optimizer=sgd
- optimizer setting `exps/adam_ssf_inr.json` optimizer=sgd
- indirect `models/coda_prompt.py:71` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/dualprompt.py:75` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/dualprompt.py:82` get_optimizer :: `optimizer = self.get_optimizer()`
- indirect `models/l2p.py:75` get_optimizer :: `optimizer = self.get_optimizer()`

## aimagelab/mammoth  [adam_wd_variable]  (ICLR 2025)

- Adam `models/bic.py:89` wd=absent:- :: `self.biasopt = Adam([corr_factors], lr=0.001)`
- Adam `models/coda_prompt.py:60` wd=absent:- :: `opt = torch.optim.Adam(**optimizer_arg)`
- Adam `models/dap.py:65` wd=expr:self.args.optim_wd :: `opt = torch.optim.Adam(_param_groups, lr=self.args.lr, weight_decay=self.args.optim_wd, betas=(0.9, 0.9), amsgrad=True)`
- Adam `models/cgil_utils/cgil_utils.py:242` wd=literal:0.0 :: `optim = torch.optim.Adam(lr=self.args.learning_rate_alignment, params=parameters, weight_decay=0.0)`
- Adam `models/cgil_utils/vae.py:127` wd=absent:- :: `optimizer = torch.optim.Adam(self.parameters(), lr=lr)`
- Adam `models/lora_prototype_utils/utils.py:15` wd=absent:- :: `return torch.optim.Adam(optimizer_arg)`
- Adam `models/star_prompt_utils/end_to_end_model.py:262` wd=expr:self.args.first_stage_weight_decay :: `opt = torch.optim.Adam(first_stage_params, lr=self.args.first_stage_lr,`
- config `models/config/bic.yaml` seq-cifar100.2000.optim_wd=0.0002
- optimizer setting `datasets/configs/seq-cifar100-224/second_order_ta.yaml` optimizer=adamw
- optimizer setting `datasets/configs/seq-cropdisease/second_order_ta.yaml` optimizer=adamw
- optimizer setting `models/config/attriclip.yaml` seq-cifar100-224.optimizer=sgd
- optimizer setting `models/config/ccic.yaml` default.optimizer=adam
- optimizer setting `models/config/coda_prompt.yaml` seq-cifar100-224.optimizer=adam
- optimizer setting `models/config/first_stage_starprompt.yaml` seq-eurosat-rgb.optimizer=sgd
- indirect `models/attriclip.py:47` get_optimizer :: `self.opt, self.custom_scheduler = self.net.get_optimizer(self.per_epoch_steps)`
- indirect `models/coda_prompt.py:50` get_optimizer :: `self.opt = self.get_optimizer()`
- indirect `models/coda_prompt.py:71` get_optimizer :: `self.opt = self.get_optimizer()`
- indirect `models/dap.py:59` get_optimizer :: `self.opt = self.get_optimizer()`

## anwarmaxsum/LEAPGEN  [adam_wd_variable]  (ICLR 2025)

- Adam `engine_leapgen.py:173` wd=expr:args.weight_decay :: `task_optimizer = optim.Adam(k_network_params, weight_decay=args.weight_decay)`
- Adam `engine_leapgen.py:542` wd=expr:args.weight_decay :: `optimizer = optim.Adam(network_params, weight_decay=args.weight_decay)`
- argparse `configs/cifar100_convprompt.py:28` --weight-decay default=0.0
- argparse `configs/cifar100_dualprompt.py:28` --weight-decay default=0.0
- argparse `configs/cifar100_l2p.py:20` --weight-decay default=0.0
- argparse `configs/cifar100_leapgen.py:28` --weight-decay default=0.0
- argparse `configs/cifar100_slca.py:28` --weight-decay default=0.0005
- argparse `configs/cub_convprompt.py:30` --weight-decay default=0.0
- indirect `main_leapgen.py:178` create_optimizer :: `optimizer = create_optimizer(args, model)`

## ZhouKanglei/ASAL_CVQA  [adam_wd_variable]  (VR-TVCG 2025)

- Adam `models/joint.py:22` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `models/ours_cap.py:26` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `models/utils/continual_model.py:37` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- config `configs/ours_crat_contlrn.yaml` weight_decay=1e-07
- config `configs/vrvqw_contlrn.yaml` weight_decay=1e-07

## ZhangLab-DeepNeuroCogLab/CSEGG  [adam_wd_variable]  (NeurIPS 2024)

- Adam `cvpods/solver/optimizer_builder.py:92` wd=expr:cfg.SOLVER.OPTIMIZER.WEIGHT_DECAY :: `optimizer = optim.Adam(`
- Adam `tools/elastic_weight_consolidation.py:17` wd=absent:- :: `self.optimizer = optim.Adam(self.model.parameters(), lr)`
- Adam `tools/.ipynb_checkpoints/elastic_weight_consolidation-checkpoint.py:17` wd=absent:- :: `self.optimizer = optim.Adam(self.model.parameters(), lr)`
- argparse `cvpods/modeling/continual_methods/kd.py:50` --weight-decay default=0.0005
- argparse `cvpods/modeling/continual_methods/.ipynb_checkpoints/kd-checkpoint.py:50` --weight-decay default=0.0005
- indirect `cvpods/engine/trainer-Copy1.py:419` build_optimizer :: `optimizer = self.build_optimizer(cfg, model)`
- indirect `cvpods/engine/trainer-Copy1.py:588` build_optimizer :: `return build_optimizer(cfg, model)`
- indirect `cvpods/engine/trainer.py:463` build_optimizer :: `optimizer = self.build_optimizer(cfg, model)`
- indirect `cvpods/engine/trainer.py:665` build_optimizer :: `return build_optimizer(cfg, model)`

## perceivelab/SER  [adam_wd_unresolved]  (NeurIPS 2024)

- Adam `models/utils/cl2branches.py:114` wd=expr:self.args.sal_weight_decay :: `return torch.optim.Adam(self.get_sal_model_parameter_groups(), lr=self.args.sal_lr,`
- indirect `models/utils/continual_model.py:147` get_optimizer :: `self.opt = get_dataset(self.args).get_optimizer(self.net.parameters(), self.args)`

## mala-lab/TPP  [adam_wd_literal]  (NeurIPS 2024)

- Adam `Baselines/bare_model.py:35` wd=expr:args.weight_decay :: `self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `Baselines/ergnn_model.py:31` wd=expr:args.weight_decay :: `self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `Baselines/ewc_model.py:26` wd=expr:args.weight_decay :: `self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `Baselines/gem_model.py:33` wd=expr:args.weight_decay :: `self.opt = optim.Adam(self.net.parameters(), lr = args.lr, weight_decay = args.weight_decay)`
- Adam `Baselines/grace.py:98` wd=literal:1e-05 :: `optimizer = torch.optim.Adam(modelgrace.parameters(), lr=lr, weight_decay=1e-5)`
- Adam `Baselines/joint_replay_all.py:28` wd=expr:args.weight_decay :: `self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `Baselines/lwf_model.py:48` wd=expr:args.weight_decay :: `self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `Baselines/mas_model.py:26` wd=expr:args.weight_decay :: `self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `Baselines/tpp_model.py:70` wd=expr:args.weight_decay :: `self.optimizers.append(torch.optim.Adam(model_param_group, lr=args.lr, weight_decay=args.weight_decay))`
- Adam `Baselines/twp_model.py:25` wd=expr:args.weight_decay :: `self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- argparse `train.py:19` --weight-decay default=0.0005

## grypesc/AdaGauss  [adam_wd_variable]  (NeurIPS 2024)

- Adam `src/approach/mvgb.py:203` wd=literal:0 :: `optimizer = torch.optim.Adam(self.model.head.parameters(), lr=self.lr, weight_decay=0)`
- Adam `src/approach/sdc.py:90` wd=expr:self.wd :: `return torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)`
- argparse `src/main_incremental.py:86` --weight-decay default=0.0
- script `scripts/aircraft-10x10.sh` --weight-decay 0.0005
- script `scripts/aircraft-20x5.sh` --weight-decay 0.0005
- script `scripts/cifar-10x10.sh` --weight-decay 0.0005
- script `scripts/cub-10x20.sh` --weight-decay 0.0005
- script `scripts/cub-20x10.sh` --weight-decay 0.0005
- script `scripts/imagenet-10x10.sh` --weight-decay 0.0005
- indirect `src/approach/ada_gauss.py:297` get_optimizer :: `optimizer, lr_scheduler = self.get_optimizer(parameters_dict if self.pretrained else parameters, t, self.wd)`
- indirect `src/approach/camp.py:153` get_optimizer :: `optimizer, lr_scheduler = self.get_optimizer(parameters, self.wd * (t == 0))`
- indirect `src/approach/legacy.py:248` get_optimizer :: `optimizer, lr_scheduler = self.get_optimizer(parameters_dict if self.pretrained else parameters, t, self.wd)`

## Minhchuyentoancbn/MoE_PromptCL  [adam_indirect]  (NeurIPS 2024)

- argparse `configs/cifar100_dualprompt.py:21` --weight-decay default=0.0
- argparse `configs/cifar100_hideprompt_5e.py:27` --weight-decay default=0.0
- argparse `configs/cifar100_hideprompt_5e.py:144` --weight_decay default=0.0005
- argparse `configs/cifar100_l2p.py:27` --weight-decay default=0.0
- argparse `configs/cifar100_norgaprompt.py:27` --weight-decay default=0.0
- argparse `configs/cifar100_norgaprompt.py:144` --weight_decay default=0.0005
- indirect `engines/dp_engine.py:262` create_optimizer :: `optimizer = create_optimizer(args, model)`
- indirect `engines/hide_promtp_wtp_and_tap_engine.py:222` create_optimizer :: `optimizer = create_optimizer(args, network_params)`
- indirect `engines/hide_promtp_wtp_and_tap_engine.py:224` create_optimizer :: `optimizer = create_optimizer(args, model)`
- indirect `engines/hide_tii_engine.py:233` create_optimizer :: `optimizer = create_optimizer(args, model)`

## fanyan0411/PsHD  [adam_wd_unresolved]  (NeurIPS 2024)

- Adam `models/il2a.py:77` wd=expr:self.args['weight_decay'] :: `optimizer = torch.optim.Adam(self._network.parameters(), lr=self.args["lr"], weight_decay=self.args["weight_decay"])`
- Adam `models/pa2s.py:78` wd=expr:self.args['weight_decay'] :: `optimizer = torch.optim.Adam(self._network.parameters(), lr=self.args["lr"], weight_decay=self.args["weight_decay"])`
- Adam `models/ssre.py:108` wd=expr:self.args['weight_decay'] :: `optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self._network.parameters(`
- Adam `utils/rl_utils/ddpg.py:123` wd=absent:- :: `self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)`
- Adam `utils/rl_utils/ddpg.py:124` wd=absent:- :: `self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)`

## Arvin0313/Mecoin-GFSCIL  [adam_wd_variable]  (NeurIPS 2024)

- Adam `pretrain.py:96` wd=expr:args.weight_decay :: `optimizer = optim.Adam(model.parameters(),`
- Adam `pretrain.py:98` wd=expr:args.weight_decay :: `optimizer_classifier = optim.Adam(classifier.parameters(),`
- Adam `pre-train/pretrain.py:88` wd=expr:args.weight_decay :: `optimizer = optim.Adam(model.parameters(),`
- Adam `utils/optimizer.py:10` wd=expr:args.weight_decay :: `optimizer = torch.optim.Adam(`
- argparse `pretrain.py:21` --weight_decay default=0.0005
- argparse `train.py:53` --weight_decay default=0.0
- argparse `pre-train/pretrain.py:20` --weight_decay default=0.0005
- optimizer setting `test.sh` optimizer=Adam
- optimizer setting `test.sh` optimizer=Adam
- optimizer setting `test.sh` optimizer=Adam
- optimizer setting `test.sh` optimizer=Adam
- indirect `train.py:166` get_optimizer :: `optimizer = get_optimizer(model, args)`
- indirect `train.py:167` get_optimizer :: `opt_mlp = get_optimizer(mlp, args)`

## Jillian555/GSIP  [adam_wd_literal]  (NeurIPS 2024)

- Adam `ERGNN/Baselines/bare_model.py:35` wd=expr:args.weight_decay :: `self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `ERGNN/Baselines/ewc_model.py:26` wd=expr:args.weight_decay :: `self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `ERGNN/Baselines/gem_model.py:33` wd=expr:args.weight_decay :: `self.opt = optim.Adam(self.net.parameters(), lr = args.lr, weight_decay = args.weight_decay)`
- Adam `ERGNN/Baselines/joint_replay_all.py:28` wd=expr:args.weight_decay :: `self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `ERGNN/Baselines/lwf_model.py:48` wd=expr:args.weight_decay :: `self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `ERGNN/Baselines/mas_model.py:26` wd=expr:args.weight_decay :: `self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `ERGNN/Baselines/twp_model.py:25` wd=expr:args.weight_decay :: `self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `SSM_CaT/train.py:30` wd=literal:0.0005 :: `opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)`
- Adam `SSM_CaT/backbones/gat.py:64` wd=literal:0.0005 :: `optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)`
- Adam `SSM_CaT/backbones/gcn.py:29` wd=literal:0.0005 :: `optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)`
- argparse `ERGNN/train.py:24` --weight-decay default=0.0005

## ZhouKanglei/MAGR_CAQA  [adam_wd_variable]  (ECCV 2024)

- Adam `models/adam.py:16` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `models/fea_gr.py:33` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `models/fea_gr.py:201` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `models/utils/continual_model.py:33` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `outputs/zkl-fscl/class-mtl/fea_gr05-buffer50/models/adam.py:16` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `outputs/zkl-fscl/class-mtl/fea_gr05-buffer50/models/fea_gr.py:33` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `outputs/zkl-fscl/class-mtl/fea_gr05-buffer50/models/fea_gr.py:201` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- Adam `outputs/zkl-fscl/class-mtl/fea_gr05-buffer50/models/utils/continual_model.py:33` wd=expr:self.args.weight_decay :: `self.opt = torch.optim.Adam(`
- config `configs/finediving.yaml` weight_decay=1e-05
- config `configs/mtl.yaml` weight_decay=1e-05
- config `configs/seven.yaml` weight_decay=1e-05

## iSEE-Laboratory/Revisting_FSCIL  [adam_wd_variable]  (ECCV24 2024)

- Adam `baseline_inc/inclearn/lib/factory.py:13` wd=expr:weight_decay :: `return optim.Adam(params, lr=lr, weight_decay=weight_decay)`
- argparse `train.py:29` -decay default=0.0005
- argparse `baseline_inc/inclearn/parser.py:87` -wd default=0.05
- argparse `baseline_inc/inclearn/parser.py:87` --weight-decay default=0.05
- config `baseline_inc/options/continual_vit_fewshot_base/cifar100_m0_F_baseline_vit_mysmall_patch4_seq_cos_300_purevit_cifar32.yaml` pretrain_config.lr_config.weight_decay=0.05
- config `baseline_inc/options/continual_vit_fewshot_base/cub200_m0_F_baseline_vit_mysmall_patch8_seq_cos_300_ra4_purevit_lrmin1e-4.yaml` pretrain_config.lr_config.weight_decay=0.05
- config `baseline_inc/options/continual_vit_fewshot_base/imagenet_pretrained_vit_my_small_patch16_224.yaml` pretrain_config.lr_config.weight_decay=0.05
- config `baseline_inc/options/continual_vit_fewshot_base/miniimagenet_m0_F_baseline_vit_mysmall_patch8_seq_cos_300_ra4_purevit_lrmin1e-6.yaml` pretrain_config.lr_config.weight_decay=0.05
- optimizer setting `baseline_inc/options/continual_vit_fewshot_base/cifar100_m0_F_baseline_vit_mysmall_patch4_seq_cos_300_purevit_cifar32.yaml` pretrain_config.lr_config.opt=adamw
- optimizer setting `baseline_inc/options/continual_vit_fewshot_base/cub200_m0_F_baseline_vit_mysmall_patch8_seq_cos_300_ra4_purevit_lrmin1e-4.yaml` pretrain_config.lr_config.opt=adamw
- optimizer setting `baseline_inc/options/continual_vit_fewshot_base/imagenet_pretrained_vit_my_small_patch16_224.yaml` pretrain_config.lr_config.opt=adamw
- optimizer setting `baseline_inc/options/continual_vit_fewshot_base/miniimagenet_m0_F_baseline_vit_mysmall_patch8_seq_cos_300_ra4_purevit_lrmin1e-6.yaml` pretrain_config.lr_config.opt=adamw
- indirect `baseline_inc/inclearn/models/base_fewshot.py:112` create_optimizer :: `self.pretrain_optimizer = create_optimizer(self.pretrain_lr_config_args, self._network)`
- indirect `baseline_inc/inclearn/models/base_fewshot.py:265` create_optimizer :: `self.pretrain_optimizer = create_optimizer(namespace_args, self._network)`
- indirect `baseline_inc/inclearn/models/base_fewshot.py:273` create_optimizer :: `self._optimizer = create_optimizer(namespace_args, group_wise_params)`
- indirect `baseline_inc/inclearn/models/base_fewshot.py:275` create_optimizer :: `self._optimizer = create_optimizer(namespace_args, self._network)`

## Fischer-Tom/iNeMo  [adam_wd_unresolved]  (ECCV24 2024)

- Adam `src/models/inemo.py:342` wd=absent:- :: `optim = torch.optim.Adam(`
- Adam `src/models/trainer.py:123` wd=expr:cfg.optimizer.weight_decay :: `self.optimizer = torch.optim.Adam(`

## MayYoY/rPPGDIL  [adam_wd_unresolved]  (ECCV24 2024)

- Adam `runner/__init__.py:44` wd=expr:self.train_config.weight_decay :: `self.optimizer = torch.optim.Adam(self.net.parameters(), lr=local_lr,`
- Adam `runner/mymethod.py:62` wd=expr:self.train_config.weight_decay :: `self.optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self.net.parameters()), lr=local_lr,`

## longrongyang/RCS-Prompt  [adam_indirect]  (ECCV24 2024)

- Adam `engines/few_shot_engine.py:87` wd=absent:- :: `optimizer = torch.optim.Adam(model.parameters(), lr=args.fs_lr)`
- argparse `configs/cifar100_continual_lora.py:21` --weight-decay default=0.0
- argparse `configs/cifar100_continual_lora.py:40` --weight_decay default=0.0005
- argparse `configs/cifar100_dualprompt.py:21` --weight-decay default=0.0
- argparse `configs/cifar100_hidelora.py:21` --weight-decay default=0.0
- argparse `configs/cifar100_hidelora.py:40` --weight_decay default=0.0005
- argparse `configs/cifar100_hideprompt_5e.py:27` --weight-decay default=0.0
- indirect `fsl.py:101` create_optimizer :: `optimizer = create_optimizer(args, model_without_ddp)`
- indirect `fsl.py:124` create_optimizer :: `optimizer = create_optimizer(args, network_params)`
- indirect `engines/continual_lora_engine.py:77` create_optimizer :: `optimizer = create_optimizer(args, model_without_ddp)`
- indirect `engines/dp_engine.py:257` create_optimizer :: `optimizer = create_optimizer(args, model)`

## Nicolas1203/mkd_ocl  [adam_wd_literal]  (ICML24 2024)

- Adam `src/buffers/protobuf.py:57` wd=literal:1e-06 :: `optim = Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)`
- Adam `src/learners/base.py:165` wd=expr:self.params.weight_decay :: `optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params.learning_rate, weight_decay=self.params.weight_decay)`
- Adam `src/learners/baselines/gsa.py:88` wd=absent:- :: `optimizer = torch.optim.Adam(`
- Adam `src/learners/baselines/ocm.py:75` wd=literal:0.0001 :: `optimizer = torch.optim.Adam(`
- Adam `src/learners/ema/gsa_ema.py:95` wd=absent:- :: `optimizer = torch.optim.Adam(`
- Adam `src/learners/sdp/gsa_sdp.py:99` wd=absent:- :: `optimizer = torch.optim.Adam(`
- Adam `src/learners/sdp/ocm_ema.py:116` wd=literal:0.0001 :: `optimizer = torch.optim.Adam(`
- argparse `config/parser.py:26` --weight-decay default=0
- argparse `config/parser.py:26` --wd default=0
- config `config/icml24/all/MMKD,tiny,m10000mbs64sbs10.yaml` weight_decay=0.0001
- config `config/icml24/all/MMKD,tiny,m2000mbs64sbs10.yaml` weight_decay=0.0001
- config `config/icml24/all/MMKD,tiny,m5000mbs64sbs10.yaml` weight_decay=0.0001
- optimizer setting `config/icml24/all/DERpp,cifar10,m1000mbs64sbs10,blurry500.yaml` optim=Adam
- optimizer setting `config/icml24/all/DERpp,cifar10,m1000mbs64sbs10.yaml` optim=Adam
- optimizer setting `config/icml24/all/DERpp,cifar10,m200mbs64sbs10,blurry500.yaml` optim=Adam
- optimizer setting `config/icml24/all/DERpp,cifar10,m200mbs64sbs10.yaml` optim=Adam
- optimizer setting `config/icml24/all/DERpp,cifar10,m500mbs64sbs10,blurry500.yaml` optim=Adam
- optimizer setting `config/icml24/all/DERpp,cifar10,m500mbs64sbs10.yaml` optim=Adam

## G-JWLEE/STELLA_code  [adam_indirect]  (ICML24 2024)

- config `configs/optim/adamw.yaml` args.weight_decay=0.001
- config `configs/optim/sgd.yaml` args.weight_decay=0.001
- optimizer setting `configs/cav_finetune_ave.yaml` defaults[4].optim=adam
- optimizer setting `configs/cav_finetune_avs.yaml` defaults[4].optim=adam
- optimizer setting `configs/cav_pretrain_audioset.yaml` defaults[4].optim=adam
- optimizer setting `configs/cav_pretrain_audioset20k.yaml` defaults[4].optim=adam
- optimizer setting `configs/cav_pretrain_mrsvtt.yaml` defaults[4].optim=adam
- optimizer setting `configs/cav_pretrain_submodule_audioset20k.yaml` defaults[4].optim=adam
- indirect `optimizers/builder.py:17` optim.__dict__ :: `opt = torch.optim.__dict__[cfg.method](`
- indirect `train_algo/run.py:137` build_optimizer :: `optimizer = optimizers.build_optimizer(args.optim, model_without_ddp,`
- indirect `train_algo/run_task_free.py:106` build_optimizer :: `optimizer = optimizers.build_optimizer(args.optim, model_without_ddp,`

## piaohongming/Powder  [adam_wd_literal]  (ICML24 2024)

- Adam `src/GLFC_hard.py:201` wd=literal:0 :: `opt = torch.optim.Adam(list(self.model.fc.parameters())+list([self.model.aggregate_weight] + list(self.model.client_fc.parameters())), lr=self.learning_rate,`
- Adam `src/GLFC_hard.py:204` wd=literal:0 :: `opt = torch.optim.Adam(self.model.module.fc.parameters()+list([self.model.module.aggregate_weight] + list(self.model.module.client_fc.parameters())), lr=self.learning_rate,`
- Adam `src/GLFC_hard.py:208` wd=literal:0 :: `opt = torch.optim.Adam(list(self.model.fc.parameters())+list([self.model.aggregate_weight] + list(self.model.client_fc.parameters())) + list(self.model.feature[-1].parameters()) + list(self.model.feature[self.model.task_id * self.model.args`
- Adam `src/GLFC_hard.py:211` wd=literal:0 :: `opt = torch.optim.Adam(self.model.module.fc.parameters()+list([self.model.module.aggregate_weight] + list(self.model.module.client_fc.parameters())) + list(self.model.module.feature[-1].parameters()) + list(self.model.module.feature[self.mo`
- Adam `src/GLFC_hard.py:215` wd=literal:0 :: `opt = torch.optim.Adam(list(self.model.fc.parameters())+list([self.model.aggregate_weight] + list(self.model.client_fc.parameters())) + list([self.model.prompt[-1]]) + list([self.model.prompt[self.model.task_id * self.model.args.num_clients`
- Adam `src/GLFC_hard.py:218` wd=literal:0 :: `opt = torch.optim.Adam(self.model.module.fc.parameters()+list([self.model.module.aggregate_weight] + list(self.model.module.client_fc.parameters())) + list([self.model.module.prompt[-1]]) + list([self.model.module.prompt[self.model.task_id `
- Adam `src/GLFC_hard.py:222` wd=literal:0 :: `opt = torch.optim.Adam(list(self.model.fc.parameters())+list([self.model.aggregate_weight] + list(self.model.client_fc.parameters())) + list([self.model.global_prompt]) + list(self.model.prompt.parameters()), lr=self.learning_rate,`
- Adam `src/GLFC_hard.py:225` wd=literal:0 :: `opt = torch.optim.Adam(self.model.module.fc.parameters()+list([self.model.module.aggregate_weight] + list(self.model.module.client_fc.parameters())) + list([self.model.module.global_prompt]) + list(self.model.prompt.parameters()), lr=self.l`
- Adam `src/GLFC_hard.py:229` wd=literal:0 :: `opt = torch.optim.Adam(list(self.model.fc.parameters())+list([self.model.aggregate_weight] + list(self.model.client_fc.parameters())), lr=self.learning_rate,`
- Adam `src/GLFC_hard.py:232` wd=literal:0 :: `opt = torch.optim.Adam(self.model.module.fc.parameters()+list([self.model.module.aggregate_weight] + list(self.model.module.client_fc.parameters())), lr=self.learning_rate,`
- config `src/fractal_learning/training/config/model/classification.yaml` weight_decay=0.0001
- config `src/fractal_learning/training/config/model/ftclass.yaml` weight_decay=5e-05
- config `src/fractal_learning/training/config/model/ftclass.yaml` param_groups[0].weight_decay=0.0001
- config `src/fractal_learning/training/config/model/medseg.yaml` weight_decay=0.0001
- config `src/fractal_learning/training/config/model/multilabelclass.yaml` weight_decay=0.0001
- config `src/fractal_learning/training/config/model/selfsupervised.yaml` weight_decay=0.0001
- indirect `src/fractal_learning/training/model/base.py:129` getattr(optim) :: `optim = getattr(torch.optim, hp.optim_name, 'AdamW')(`

## liangyanshuo/InfLoRA  [adam_wd_variable]  (CVPR 2024)

- Adam `methods/inflora.py:168` wd=expr:self.init_weight_decay :: `optimizer = optim.Adam(self._network.parameters(),lr=self.init_lr,weight_decay=self.init_weight_decay, betas=(0.9,0.999))`
- Adam `methods/inflora.py:179` wd=expr:self.weight_decay :: `optimizer = optim.Adam(self._network.parameters(),lr=self.lrate,weight_decay=self.weight_decay, betas=(0.9,0.999))`
- Adam `methods/inflora_ca.py:187` wd=expr:self.init_weight_decay :: `optimizer = optim.Adam(self._network.parameters(),lr=self.init_lr,weight_decay=self.init_weight_decay, betas=(0.9,0.999))`
- Adam `methods/inflora_ca.py:198` wd=expr:self.weight_decay :: `optimizer = optim.Adam(self._network.parameters(),lr=self.lrate,weight_decay=self.weight_decay, betas=(0.9,0.999))`
- Adam `methods/inflora_ca1.py:199` wd=expr:self.weight_decay :: `optimizer = optim.Adam(self._network.parameters(),lr=self.lrate,weight_decay=self.weight_decay, betas=(0.9,0.999))`
- Adam `methods/inflora_domain.py:185` wd=expr:self.weight_decay :: `optimizer = optim.Adam(self._network.parameters(),lr=self.lrate,weight_decay=self.weight_decay, betas=(0.9,0.999))`
- Adam `methods/inflorab5.py:163` wd=expr:self.init_weight_decay :: `optimizer = optim.Adam(self._network.parameters(),lr=self.init_lr,weight_decay=self.init_weight_decay, betas=(0.9,0.999))`
- Adam `methods/inflorab5.py:174` wd=expr:self.weight_decay :: `optimizer = optim.Adam(self._network.parameters(),lr=self.lrate,weight_decay=self.weight_decay, betas=(0.9,0.999))`
- Adam `methods/inflorab5_domain.py:185` wd=expr:self.weight_decay :: `optimizer = optim.Adam(self._network.parameters(),lr=self.lrate,weight_decay=self.weight_decay, betas=(0.9,0.999))`
- Adam `methods/sprompt_coda.py:101` wd=expr:self.init_weight_decay :: `optimizer = optim.Adam(self._network.parameters(),lr=self.init_lr,weight_decay=self.init_weight_decay, betas=(0.9,0.999))`
- config `configs/cifar100_infloraca.json` weight_decay=0.001
- optimizer setting `configs/cifar100_inflora.json` optim=adam
- optimizer setting `configs/cifar100_inflorab5.json` optim=adam
- optimizer setting `configs/cifar100_infloraca.json` optim=sgd
- optimizer setting `configs/domainnet_inflora.json` optim=sgd
- optimizer setting `configs/domainnet_inflorab5.json` optim=sgd
- optimizer setting `configs/mimg10_inflora.json` optim=adam

## zhoujiahuan1991/CVPR2024-FCS  [adam_wd_variable]  (CVPR 2024)

- Adam `models/fcs.py:153` wd=expr:self.args['weight_decay'] :: `optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self._network.parameters()), lr=self.args["lr"], weight_decay=self.args["weight_decay"])`
- config `exps/fcs/cifar100/10/second_stage.json` weight_decay=0.0002
- config `exps/fcs/cifar100/20/first_stage.json` weight_decay=0.0002
- config `exps/fcs/cifar100/20/second_stage.json` weight_decay=0.0002
- config `exps/fcs/cifar100/5/first_stage.json` weight_decay=0.0002
- config `exps/fcs/cifar100/5/second_stage.json` weight_decay=0.0002
- config `exps/fcs/imagenet/first_stage.json` weight_decay=0.0002

## scok30/tass  [adam_wd_literal]  (CVPR 2024)

- Adam `PASS.py:99` wd=literal:0.0002 :: `opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=2e-4)`
- Adam `jointSSL.py:82` wd=literal:0.0002 :: `opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=2e-4)`
- Adam `Tiny-ImageNet/jointSSL_tiny.py:77` wd=literal:0.0002 :: `opt = torch.optim.Adam(self.model.parameters(), lr=self.args.learning_rate, weight_decay=2e-4)`

## isCDX2/DYSON  [adam_wd_variable]  (CVPR 2024)

- Adam `DYSON/trainer.py:365` wd=expr:self.args.weight_decay :: `opt = torch.optim.Adam(self.model.mirror.parameters(), lr=self.args.learning_rate * 0.2,`
- Adam `DYSON/trainer.py:216` wd=expr:self.args.weight_decay :: `opt1 = torch.optim.Adam(self.model.mirror.parameters(), lr=self.args.learning_rate,`
- argparse `DYSON/main.py:24` --weight_decay default=5e-06

## JiazuoYu/MoE-Adapters4CL  [adam_wd_literal]  (CVPR 2024)

- Adam `mtil/src/models/AutoEncoder.py:160` wd=literal:0.0001 :: `optimizer_encoder = optim.Adam(model_autoencoder.parameters(), lr=0.003, weight_decay=0.0001)`
- Adam `mtil/src/models/few_shot_AutoEncoder.py:192` wd=literal:0.0001 :: `optimizer_encoder = optim.Adam(model_autoencoder.parameters(), lr=0.003, weight_decay=0.0001)`
- argparse `mtil/src/args.py:14` --wd default=0.0
- argparse `mtil/src/args.py:70` --l2 default=0

## yeerwen/MedCoSS  [adam_wd_variable]  (CVPR 2024)

- Adam `Downstream/Dim_2/Glas/nnunet/model_training.py:239` wd=absent:- :: `optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate)`
- Adam `Downstream/Dim_2/Glas/nnunet/training/network_training/nnUNetTrainer.py:269` wd=expr:self.weight_decay :: `self.optimizer = torch.optim.Adam(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,`
- Adam `Downstream/Dim_2/Glas/nnunet/training/network_training/nnUNet_variants/optimizer_and_lr/nnUNetTrainerV2_Adam.py:23` wd=expr:self.weight_decay :: `self.optimizer = torch.optim.Adam(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay, amsgrad=True)`
- Adam `Downstream/Dim_2/Glas/nnunet/training/network_training/nnUNet_variants/optimizer_and_lr/nnUNetTrainerV2_Adam_ReduceOnPlateau.py:34` wd=expr:self.weight_decay :: `self.optimizer = torch.optim.Adam(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,`
- Adam `Downstream/Dim_2/Glas/nnunet/utilities/distributed.py:73` wd=absent:- :: `opt = Adam(c.parameters())`
- Adam `Downstream/Dim_2/QaTa_CoV19/nnunet/model_training.py:239` wd=absent:- :: `optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate)`
- Adam `Downstream/Dim_2/QaTa_CoV19/nnunet/training/network_training/nnUNetTrainer.py:269` wd=expr:self.weight_decay :: `self.optimizer = torch.optim.Adam(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,`
- Adam `Downstream/Dim_2/QaTa_CoV19/nnunet/training/network_training/nnUNet_variants/optimizer_and_lr/nnUNetTrainerV2_Adam.py:23` wd=expr:self.weight_decay :: `self.optimizer = torch.optim.Adam(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay, amsgrad=True)`
- Adam `Downstream/Dim_2/QaTa_CoV19/nnunet/training/network_training/nnUNet_variants/optimizer_and_lr/nnUNetTrainerV2_Adam_ReduceOnPlateau.py:34` wd=expr:self.weight_decay :: `self.optimizer = torch.optim.Adam(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,`
- Adam `Downstream/Dim_2/QaTa_CoV19/nnunet/utilities/distributed.py:73` wd=absent:- :: `opt = Adam(c.parameters())`
- argparse `main_pretrain_medcoss.py:47` --weight_decay default=0.05
- argparse `main_pretrain_single_modal.py:63` --weight_decay default=0.05
- argparse `Downstream/Dim_2/Glas/evaluate.py:83` --weight_decay default=0.0005
- argparse `Downstream/Dim_2/Glas/train.py:67` --weight_decay default=3e-05
- argparse `Downstream/Dim_2/QaTa_CoV19/evaluate.py:87` --weight_decay default=0.0005
- argparse `Downstream/Dim_2/QaTa_CoV19/train.py:66` --weight_decay default=3e-05
- script `run_ssl.sh` --weight_decay 0.05
- script `run_ssl.sh` --weight_decay 0.05
- script `run_ssl.sh` --weight_decay 0.05
- script `run_ssl.sh` --weight_decay 0.05
- script `run_ssl.sh` --weight_decay 0.05

## maorong-wang/CCL-DC  [adam_wd_literal]  (CVPR 2024)

- Adam `src/buffers/protobuf.py:58` wd=literal:1e-06 :: `optim = Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)`
- Adam `src/learners/baseline/base.py:145` wd=expr:self.params.weight_decay :: `optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params.learning_rate, weight_decay=self.params.weight_decay)`
- Adam `src/learners/baseline/gsa.py:117` wd=expr:self.params.weight_decay :: `optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params.learning_rate, weight_decay=self.params.weight_decay)`
- Adam `src/learners/ccldc/baseccl.py:199` wd=expr:self.params.weight_decay :: `optimizer = torch.optim.Adam(self.model1.parameters(), lr=self.params.learning_rate, weight_decay=self.params.weight_decay)`
- Adam `src/learners/ccldc/baseccl.py:220` wd=expr:self.params.weight_decay :: `optimizer = torch.optim.Adam(self.model2.parameters(), lr=lr, weight_decay=self.params.weight_decay)`
- Adam `src/learners/ccldc/derppccl.py:59` wd=expr:self.params.weight_decay :: `optimizer = torch.optim.Adam(self.model2.parameters(), lr=self.params.learning_rate, weight_decay=self.params.weight_decay)`
- Adam `src/utils/AdaIN/train.py:112` wd=absent:- :: `optimizer = torch.optim.Adam(network.decoder.parameters(), lr=args.lr)`
- argparse `config/parser.py:26` --weight-decay default=0
- argparse `config/parser.py:26` --wd default=0
- config `config/CVPR24/cifar10/DERPP,c10,m1000.yaml` weight_decay=0.0001
- config `config/CVPR24/cifar10/DERPP,c10,m500.yaml` weight_decay=0.0001
- config `config/CVPR24/cifar10/DERPPCCLDC,c10,m1000.yaml` weight_decay=0.0001
- config `config/CVPR24/cifar10/DERPPCCLDC,c10,m500.yaml` weight_decay=0.0001
- config `config/CVPR24/cifar10/ER,c10,m1000.yaml` weight_decay=0.0001
- config `config/CVPR24/cifar10/ER,c10,m500.yaml` weight_decay=0.0001
- optimizer setting `config/CVPR24/cifar10/DERPP,c10,m1000.yaml` optim=AdamW
- optimizer setting `config/CVPR24/cifar10/DERPP,c10,m500.yaml` optim=AdamW
- optimizer setting `config/CVPR24/cifar10/DERPPCCLDC,c10,m1000.yaml` optim=AdamW
- optimizer setting `config/CVPR24/cifar10/DERPPCCLDC,c10,m500.yaml` optim=AdamW
- optimizer setting `config/CVPR24/cifar10/ER,c10,m1000.yaml` optim=AdamW
- optimizer setting `config/CVPR24/cifar10/ER,c10,m500.yaml` optim=AdamW
- indirect `src/models/dti/trainer.py:111` get_optimizer :: `self.optimizer = get_optimizer(optimizer_name)([`

## CVIR/ConvPrompt  [adam_wd_variable]  (CVPR 2024)

- Adam `engine.py:263` wd=expr:args.weight_decay :: `optimizer = optim.Adam(network_params, weight_decay=args.weight_decay)`
- argparse `configs/cifar100_convprompt.py:28` --weight-decay default=0.0
- argparse `configs/cifar100_dualprompt.py:28` --weight-decay default=0.0
- argparse `configs/cifar100_l2p.py:20` --weight-decay default=0.0
- argparse `configs/cifar100_slca.py:28` --weight-decay default=0.0005
- argparse `configs/cub_convprompt.py:29` --weight-decay default=0.0
- argparse `configs/cub_dualprompt.py:29` --weight-decay default=0.0
- indirect `main.py:144` create_optimizer :: `optimizer = create_optimizer(args, model)`

## sun-hailong/CVPR24-Ease  [adam_wd_variable]  (CVPR 2024)

- Adam `models/ease.py:281` wd=expr:self.weight_decay :: `optimizer = optim.Adam(`
- config `exps/ease_cifar.json` weight_decay=0.0005
- config `exps/ease_cifar_in21k.json` weight_decay=0.0005
- config `exps/ease_cub.json` weight_decay=0.0005
- config `exps/ease_cub_in21k.json` weight_decay=0.0005
- config `exps/ease_ina.json` weight_decay=0.005
- config `exps/ease_ina_in21k.json` weight_decay=0.005
- optimizer setting `exps/ease_cifar.json` optimizer=sgd
- optimizer setting `exps/ease_cifar_in21k.json` optimizer=sgd
- optimizer setting `exps/ease_cub.json` optimizer=sgd
- optimizer setting `exps/ease_cub_in21k.json` optimizer=sgd
- optimizer setting `exps/ease_ina.json` optimizer=sgd
- optimizer setting `exps/ease_ina_in21k.json` optimizer=sgd
- indirect `models/ease.py:257` get_optimizer :: `optimizer = self.get_optimizer(lr=self.args["init_lr"])`
- indirect `models/ease.py:267` get_optimizer :: `optimizer = self.get_optimizer(lr=self.args["later_lr"])`

## AnAppleCore/MOSE  [adam_wd_variable]  (CVPR 2024)

- Adam `continual_learning_evaluate.py:185` wd=expr:train_args.wd :: `optimizer = torch.optim.Adam(`
- Adam `multi_runs.py:46` wd=expr:args.wd :: `optimizer = Adam(model.parameters(), args.lr, weight_decay=args.wd)`
- Adam `multi_runs_joint.py:84` wd=expr:args.wd :: `optimizer = Adam(model.parameters(), args.lr, weight_decay=args.wd)`
- argparse `main.py:30` --wd default=0.0001

## simomagi/elastic_feature_consolidation  [adam_wd_unresolved]  (ICLR 2024)

- Adam `continual_learning/utils/OptimizerManager.py:50` wd=expr:custom_weight_decay :: `optimizer = torch.optim.Adam(params_to_optimize, lr=lr_first_task, weight_decay=custom_weight_decay)`
- Adam `continual_learning/utils/OptimizerManager.py:86` wd=expr:custom_weight_decay :: `optimizer = torch.optim.Adam([{'params': head_params, 'lr':head_lr},`
- Adam `continual_learning/utils/OptimizerManager.py:98` wd=expr:custom_weight_decay :: `optimizer =  torch.optim.Adam(params_to_optimize, lr=backbone_lr, weight_decay=custom_weight_decay)`
- indirect `continual_learning/IncrementalApproach.py:52` get_optimizer :: `self.optimizer, self.reduce_lr_on_plateau  = self.optimizer_manager.get_optimizer(task_id, self.model, self.auxiliary_classifier)`

## microsoft/LMOps  [adam_wd_variable]  (ICLR 2024)

- Adam `data_selection/train_eval_utils/base_trainer.py:77` wd=expr:args.weight_decay :: `optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, eps=args.adam_eps, betas=(args.adam_beta, args.adam_beta2))`
- Adam `dpkd/transformers/examples/research_projects/bertabs/modeling_bertabs.py:1027` wd=absent:- :: `"encoder": torch.optim.Adam(`
- Adam `dpkd/transformers/examples/research_projects/bertabs/modeling_bertabs.py:1033` wd=absent:- :: `"decoder": torch.optim.Adam(`
- Adam `dpkd/transformers/examples/research_projects/information-gain-filtration/igf/igf.py:299` wd=absent:- :: `q_optimizer = torch.optim.Adam(secondary_learner.parameters(), lr=0.00001)`
- Adam `dpkd/transformers/examples/research_projects/performer/run_mlm_performer.py:604` wd=expr:training_args.weight_decay :: `optimizer = Adam(`
- Adam `dpkd/transformers/examples/research_projects/pplm/run_pplm_discrim_train.py:452` wd=absent:- :: `optimizer = optim.Adam(discriminator.parameters(), lr=0.0001)`
- Adam `dpkd/transformers/examples/research_projects/vqgan-clip/VQGAN_CLIP.py:160` wd=absent:- :: `optim = torch.optim.Adam([vector], lr=self.lr)`
- Adam `promptist/aesthetic/inference.py:58` wd=absent:- :: `optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)`
- Adam `promptist/aesthetic/simple_inference.py:81` wd=absent:- :: `optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)`
- Adam `promptist/aesthetic/train_predictor.py:100` wd=absent:- :: `optimizer = torch.optim.Adam(model.parameters())`
- argparse `data_selection/arguments.py:156` --weight-decay default=0.01
- argparse `dpkd/arguments.py:151` --weight-decay default=0.01
- argparse `dpkd/transformers/examples/legacy/run_openai_gpt.py:142` --weight_decay default=0.01
- argparse `dpkd/transformers/examples/legacy/run_swag.py:541` --weight_decay default=0.0
- argparse `dpkd/transformers/examples/legacy/pytorch-lightning/lightning_base.py:259` --weight_decay default=0.0
- argparse `dpkd/transformers/examples/legacy/question-answering/run_squad.py:593` --weight_decay default=0.0
- config `learn-to-coach/verl/verl/trainer/config/ppo_megatron_trainer.yaml` actor_rollout_ref.actor.optim.weight_decay=0.01
- config `learn-to-coach/verl/verl/trainer/config/ppo_megatron_trainer.yaml` critic.optim.weight_decay=0.01
- config `learn-to-coach/verl/verl/trainer/config/ppo_trainer.yaml` actor_rollout_ref.actor.optim.weight_decay=0.01
- config `learn-to-coach/verl/verl/trainer/config/ppo_trainer.yaml` critic.optim.weight_decay=0.01
- config `learn-to-coach/verl/verl/trainer/config/sft_trainer.yaml` optim.weight_decay=0.01
- config `llm-as-a-coach/verl/verl/trainer/config/ppo_megatron_trainer.yaml` actor_rollout_ref.actor.optim.weight_decay=0.01
- script `data_selection/scripts/data_scorer/train.sh` --weight-decay 0.01
- script `data_selection/scripts/pretrain/1.7B_bsl.sh` --weight-decay 0.01
- script `data_selection/scripts/pretrain/1.7B_pds.sh` --weight-decay 0.01
- script `data_selection/scripts/pretrain/160M_bsl.sh` --weight-decay 0.01
- script `data_selection/scripts/pretrain/160M_pds.sh` --weight-decay 0.01
- script `data_selection/scripts/pretrain/1B_bsl.sh` --weight-decay 0.01
- optimizer setting `dpkd/transformers/examples/research_projects/wav2vec2/ds_config_wav2vec2_zero2.json` optimizer.type=AdamW
- optimizer setting `dpkd/transformers/examples/research_projects/wav2vec2/ds_config_wav2vec2_zero3.json` optimizer.type=AdamW
- optimizer setting `dpkd/transformers/tests/deepspeed/ds_config_zero2.json` optimizer.type=AdamW
- optimizer setting `dpkd/transformers/tests/deepspeed/ds_config_zero3.json` optimizer.type=AdamW
- optimizer setting `learn-to-coach/verl/verl/trainer/config/ppo_megatron_trainer.yaml` actor_rollout_ref.actor.optim.optimizer=adam
- optimizer setting `learn-to-coach/verl/verl/trainer/config/ppo_megatron_trainer.yaml` critic.optim.optimizer=adam
- indirect `data_selection/pmp_solver/trainer.py:32` get_optimizer :: `self.optimizer = self.get_optimizer(self.model, args)`
- indirect `data_selection/train_eval_utils/base_trainer.py:117` get_optimizer :: `optimizer = self.get_optimizer(model, args)`
- indirect `dpkd/evaluate.py:149` get_optimizer :: `optimizer = get_optimizer(args, model)`
- indirect `dpkd/main.py:149` get_optimizer :: `optimizer = get_optimizer(args, model)`

## JingyangQiao/prompt-gradient-projection  [adam_indirect]  (ICLR 2024)

- argparse `dualprompt-pgp/configs/cifar100_10_dualprompt_pgp.py:22` --weight-decay default=0.0
- argparse `dualprompt-pgp/configs/cifar100_20_dualprompt_pgp.py:26` --weight-decay default=0.0
- argparse `dualprompt-pgp/configs/cub200_dualprompt_pgp.py:26` --weight-decay default=0.0
- argparse `dualprompt-pgp/configs/imr_dualprompt_pgp.py:22` --weight-decay default=0.0
- argparse `dualprompt-pgp/configs/tinyimagenet_dualprompt_pgp.py:26` --weight-decay default=0.0
- argparse `l2p-pgp/configs/cifar100_10_l2p_pgp.py:22` --weight-decay default=0.0
- config `clip-pgp/configs/cifar100_split.json` weight_decay=0.0002
- indirect `dualprompt-pgp/engine.py:266` create_optimizer :: `optimizer = create_optimizer(args, model)`
- indirect `dualprompt-pgp/main.py:131` create_optimizer :: `optimizer = create_optimizer(args, model_without_ddp)`
- indirect `l2p-pgp/engine.py:292` create_optimizer :: `optimizer = create_optimizer(args, model)`
- indirect `l2p-pgp/main.py:125` create_optimizer :: `optimizer = create_optimizer(args, model_without_ddp)`

## grypesc/SEED  [adam_wd_variable]  (ICLR 2024)

- Adam `src/approach/mvgb.py:203` wd=literal:0 :: `optimizer = torch.optim.Adam(self.model.head.parameters(), lr=self.lr, weight_decay=0)`
- Adam `src/approach/sdc.py:90` wd=expr:self.wd :: `return torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)`
- argparse `src/main_incremental.py:85` --weight-decay default=0.0
- script `cifar10x10.sh` --weight-decay 0.0005
- script `cifar20x5.sh` --weight-decay 0.0005
- script `cifar50x2.sh` --weight-decay 0.0005
- script `domainnet12x25.sh` --weight-decay 0.001
- script `domainnet24x10.sh` --weight-decay 0.001
- script `domainnet36x5.sh` --weight-decay 0.001
- indirect `src/approach/soil.py:97` get_optimizer :: `optimizer, lr_scheduler = self.get_optimizer(parameters, self.wd)`

## libo-huang/eTag  [adam_wd_variable]  (AAAI 2024)

- Adam `eTag_train.py:80` wd=expr:args.weight_decay :: `optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `eTag_train.py:98` wd=absent:- :: `optimizer_cvae = torch.optim.Adam(cvae.parameters(), lr=vae_lr)`
- argparse `opts_eTag.py:29` -weight_decay default=0.0002

## MIV-XJTU/EvoPrompt  [adam_wd_variable]  (AAAI 2024)

- Adam `inclearn/lib/factory.py:24` wd=expr:weight_decay :: `return optim.Adam(params, lr=lr, weight_decay=weight_decay)`
- Adam `inclearn/lib/loops/generators.py:225` wd=absent:- :: `optimizer_e = torch.optim.Adam(autoencoder.encoder.parameters(), lr=lr)`
- Adam `inclearn/lib/loops/generators.py:226` wd=absent:- :: `optimizer_d = torch.optim.Adam(autoencoder.discriminator.parameters(), lr=lr)`
- Adam `inclearn/lib/loops/generators.py:227` wd=absent:- :: `optimizer_g = torch.optim.Adam(autoencoder.decoder.parameters(), lr=lr)`
- Adam `inclearn/models/zil.py:1679` wd=absent:- :: `opt = torch.optim.Adam(clf.parameters(), lr=0.001)`
- Adam `inclearn/models/zil.py:1644` wd=absent:- :: `opt = torch.optim.Adam(clf.parameters(), lr=0.001)`
- argparse `inclearn/parser.py:56` -wd default=5e-05
- argparse `inclearn/parser.py:56` --weight-decay default=5e-05
- config `options/bic/bic_cifar100.yaml` weight_decay=0.0002
- config `options/bic/bic_imagenet100.yaml` weight_decay=0.0001
- config `options/bic/bic_imagenet1000.yaml` weight_decay=0.0001
- config `options/gdumb/gdumb_cifar100.yaml` weight_decay=1e-06
- config `options/gdumb/gdumb_cutmix_cifar100.yaml` weight_decay=1e-06
- config `options/icarl/icarl_cifar100.yaml` weight_decay=5e-05
- optimizer setting `options/bic/bic_cifar100.yaml` optimizer=sgd
- optimizer setting `options/bic/bic_imagenet100.yaml` optimizer=sgd
- optimizer setting `options/bic/bic_imagenet1000.yaml` optimizer=sgd
- optimizer setting `options/evoprompt/evoprompt_cifar100_b0.yaml` optimizer.opt=adam
- optimizer setting `options/evoprompt/evoprompt_core50_b0.yaml` optimizer.opt=adam
- optimizer setting `options/evoprompt/evoprompt_imagenet_r_b0.yaml` optimizer.opt=adam
- indirect `inclearn/models/baseline.py:373` create_optimizer :: `self._optimizer = create_optimizer(self._optimizer_config, params)`
- indirect `inclearn/models/e2e.py:103` get_optimizer :: `optimizer = factory.get_optimizer(`
- indirect `inclearn/models/e2e.py:119` get_optimizer :: `optimizer = factory.get_optimizer(`
- indirect `inclearn/models/e2e.py:90` get_optimizer :: `optimizer = factory.get_optimizer(`

## ShiWuxuan/PRAKA  [adam_wd_literal]  (ICCV 2023)

- Adam `Cifar100/jointSSL.py:77` wd=literal:0.0002 :: `opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=2e-4)`
- Adam `Imagenet-Subset/jointSSL_subset.py:67` wd=literal:0.0002 :: `opt = torch.optim.Adam(self.model.parameters(), lr=self.args.learning_rate, weight_decay=2e-4)`
- Adam `Tiny-ImageNet/jointSSL_tiny.py:69` wd=literal:0.0002 :: `opt = torch.optim.Adam(self.model.parameters(), lr=self.args.learning_rate, weight_decay=2e-4)`

## TamashaM/NAPA-VQ  [adam_wd_literal]  (ICCV 2023)

- Adam `Finetune.py:69` wd=literal:0.0002 :: `self.opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=2e-4)`
- Adam `Finetune.py:71` wd=literal:0.0002 :: `self.opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate * 0.1, weight_decay=2e-4)`
- Adam `NAPAVQ.py:99` wd=literal:0.0002 :: `self.opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=2e-4)`
- Adam `NAPAVQ.py:102` wd=literal:0.0002 :: `self.opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate * 0.1, weight_decay=2e-4)`
- Adam `NAPAVQ_imagenet.py:118` wd=literal:0.0002 :: `self.opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate * 0.1, weight_decay=2e-4)`
- Adam `NAPAVQ_tiny.py:100` wd=literal:0.0002 :: `self.opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=2e-4)`
- Adam `NAPAVQ_tiny.py:103` wd=literal:0.0002 :: `self.opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate * 0.1, weight_decay=2e-4)`

## weiguoPian/AV-CIL_ICCV2023  [adam_wd_variable]  (ICCV 2023)

- Adam `AFC/train_incremental_afc.py:295` wd=expr:args.weight_decay :: `opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)`
- Adam `LwF/train_incremental_lwf.py:84` wd=expr:args.weight_decay :: `opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `SSIL/train_incremental_ssil.py:89` wd=expr:args.weight_decay :: `opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `fine_tuning/train_incremental_fine_tuning.py:74` wd=expr:args.weight_decay :: `opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `iCaRL/train_incremental_icarl.py:183` wd=expr:args.weight_decay :: `opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- Adam `ours/train_incremental_ours.py:118` wd=expr:args.weight_decay :: `opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- argparse `AFC/train_incremental_afc.py:568` --weight_decay default=0.0001
- argparse `LwF/train_incremental_lwf.py:286` --weight_decay default=0.0001
- argparse `SSIL/train_incremental_ssil.py:334` --weight_decay default=0.0001
- argparse `fine_tuning/train_incremental_fine_tuning.py:243` --weight_decay default=0.0001
- argparse `iCaRL/train_incremental_icarl.py:427` --weight_decay default=0.0001
- argparse `ours/train_incremental_ours.py:346` --weight_decay default=0.0001
- script `run_incremental_afc.sh` --weight_decay 0.0001
- script `run_incremental_fine_tuning.sh` --weight_decay 0.0001
- script `run_incremental_icarl.sh` --weight_decay 0.0001
- script `run_incremental_lwf.sh` --weight_decay 0.0001
- script `run_incremental_ours.sh` --weight_decay 0.0001
- script `run_incremental_ssil.sh` --weight_decay 0.0001

## weilllllls/OnPro  [adam_wd_literal]  (ICCV 2023)

- Adam `multi_runs.py:28` wd=literal:0.0001 :: `optimizer = Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)`

## gydpku/GSA  [adam_wd_literal]  (CVPR 2023)

- Adam `test_cifar100.py:68` wd=literal:0.0001 :: `Optimizer = Adam(Basic_model.parameters(), lr=0.001, betas=(0.9, 0.99),`

## xfflzl/CIM-CIL  [adam_wd_unresolved]  (CVPR 2023)

- Adam `models/der.py:91` wd=expr:self._args['init_weight_decay'] :: `phi_optimizer = optim.Adam([p for (n, p) in phi_parameters.items()], lr=self._args['init_phi_lr'], weight_decay=self._args['init_weight_decay'])`
- Adam `models/der.py:97` wd=expr:self._args['incre_weight_decay'] :: `phi_optimizer = optim.Adam([p for (n, p) in phi_parameters.items()], lr=self._args['incre_phi_lr'], weight_decay=self._args['incre_weight_decay'])`
- Adam `models/foster.py:102` wd=expr:self._args['init_weight_decay'] :: `phi_optimizer = optim.Adam([p for (n, p) in phi_parameters.items()], lr=self._args['init_phi_lr'], weight_decay=self._args['init_weight_decay'])`
- Adam `models/foster.py:116` wd=expr:self._args['incre_weight_decay'] :: `phi_optimizer = optim.Adam([p for (n, p) in phi_parameters.items()], lr=self._args['incre_phi_lr'], weight_decay=self._args['incre_weight_decay'])`

## k-gyuhak/WPTP  [adam_wd_variable]  (NeurIPS 2022)

- Adam `main.py:256` wd=expr:args.wd :: `optimizer = optim.Adam(params, lr=lr, weight_decay=args.wd)`
- Adam `main.py:283` wd=absent:- :: `linear_optim = torch.optim.Adam(linear.parameters(), lr=1e-3, betas=(.9, .999))`
- Adam `main.py:724` wd=expr:args.wd :: `optimizer = torch.optim.Adam(`
- argparse `args.py:54` --wd default=0.0001
- optimizer setting `experiments/GG/configs/cifar100_10t.yaml` optimizer=adam
- optimizer setting `experiments/GG/configs/cifar100_10t_csi.yaml` optimizer=lars
- optimizer setting `experiments/GG/configs/cifar100_20t.yaml` optimizer=adam
- optimizer setting `experiments/GG/configs/cifar100_20t_csi.yaml` optimizer=lars
- optimizer setting `experiments/GG/configs/cifar10_5t.yaml` optimizer=adam
- optimizer setting `experiments/GG/configs/cifar10_5t_csi.yaml` optimizer=lars

## QueuQ/CGLB  [adam_wd_variable]  (NeurIPS 2022)

- Adam `GCGL/Baselines/New_GCGL_model.py:40` wd=absent:- :: `self.optimizer = Adam(model.parameters(), lr=args['lr'])`
- Adam `GCGL/Baselines/bare_model.py:29` wd=absent:- :: `self.optimizer = Adam(model.parameters(), lr=args['lr'])`
- Adam `GCGL/Baselines/ewc_model.py:30` wd=absent:- :: `self.optimizer = Adam(model.parameters(), lr=args['lr'])`
- Adam `GCGL/Baselines/gem_model.py:33` wd=absent:- :: `self.optimizer = Adam(model.parameters(), lr=args['lr'])`
- Adam `GCGL/Baselines/jointtrain_model.py:40` wd=absent:- :: `self.optimizer = Adam(model.parameters(), lr=args['lr'])`
- Adam `GCGL/Baselines/jointtrain_model.py:46` wd=absent:- :: `self.optimizer = Adam(model.parameters(), lr=args['lr'])`
- Adam `GCGL/Baselines/lwf_model.py:44` wd=absent:- :: `self.optimizer = Adam(model.parameters(), lr=args['lr'])`
- Adam `GCGL/Baselines/mas_model.py:32` wd=absent:- :: `self.optimizer = Adam(model.parameters(), lr=args['lr'])`
- Adam `GCGL/Baselines/twp_model.py:31` wd=absent:- :: `self.optimizer = Adam(model.parameters(), lr=args['lr'])`
- Adam `NCGL/Baselines/New_NCGL_model.py:43` wd=expr:args.weight_decay :: `self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- argparse `NCGL/train.py:19` --weight-decay default=0.0005

## google-research/l2p  [adam_wd_unresolved]  (ECCV 2022)

- Adam `train_continual.py:75` wd=expr:config.weight_decay :: `p_opt = flax.optim.Adam(weight_decay=config.weight_decay)`
- Adam `train_continual.py:76` wd=literal:0 :: `p_nowd_opt = flax.optim.Adam(weight_decay=0)`
- Adam `train_continual.py:79` wd=expr:config.weight_decay :: `opt_def = flax.optim.Adam(weight_decay=config.weight_decay)`
- Adam `train_continual.py:95` wd=expr:config.weight_decay :: `p_normal_opt = flax.optim.Adam(weight_decay=config.weight_decay)`
- Adam `train_continual.py:96` wd=literal:0 :: `p_freeze_opt = flax.optim.Adam(weight_decay=0)`
- indirect `train_continual.py:145` create_optimizer :: `optimizer = create_optimizer(config, params)`
- indirect `train_continual.py:538` create_optimizer :: `optimizer = create_optimizer(config, state.optimizer.target)`

## Impression2805/CVPR21_PASS  [adam_wd_literal]  (CVPR, 2021)

- Adam `PASS.py:94` wd=literal:0.0002 :: `opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=2e-4)`
- Adam `ImageNet-Subset/main_PASS_imagenet.py:108` wd=literal:0.0002 :: `opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=2e-4)`
- Adam `Tiny-ImageNet/PASS_tiny.py:69` wd=literal:0.0002 :: `opt = torch.optim.Adam(self.model.parameters(), lr=self.args.learning_rate, weight_decay=2e-4)`

## arthurdouillard/incremental_learning.pytorch  [adam_wd_variable]  (ECCV 2020)

- Adam `inclearn/lib/factory.py:16` wd=expr:weight_decay :: `return optim.Adam(params, lr=lr, weight_decay=weight_decay)`
- Adam `inclearn/lib/loops/generators.py:215` wd=absent:- :: `optimizer_e = torch.optim.Adam(autoencoder.encoder.parameters(), lr=lr)`
- Adam `inclearn/lib/loops/generators.py:216` wd=absent:- :: `optimizer_d = torch.optim.Adam(autoencoder.discriminator.parameters(), lr=lr)`
- Adam `inclearn/lib/loops/generators.py:217` wd=absent:- :: `optimizer_g = torch.optim.Adam(autoencoder.decoder.parameters(), lr=lr)`
- Adam `inclearn/models/zil.py:1486` wd=absent:- :: `opt = torch.optim.Adam(clf.parameters(), lr=0.001)`
- Adam `inclearn/models/zil.py:1460` wd=absent:- :: `opt = torch.optim.Adam(clf.parameters(), lr=0.001)`
- argparse `inclearn/parser.py:56` -wd default=5e-05
- argparse `inclearn/parser.py:56` --weight-decay default=5e-05
- config `hyperexps/20190716_ucir_inc10.yaml` weight_decay=0.0005
- config `options/bic/bic_cifar100.yaml` weight_decay=0.0002
- config `options/bic/bic_imagenet100.yaml` weight_decay=0.0001
- config `options/bic/bic_imagenet1000.yaml` weight_decay=0.0001
- config `options/gdumb/gdumb_cifar100.yaml` weight_decay=1e-06
- config `options/gdumb/gdumb_cutmix_cifar100.yaml` weight_decay=1e-06
- optimizer setting `hyperexps/20190716_ucir_inc10.yaml` optimizer=sgd
- optimizer setting `options/bic/bic_cifar100.yaml` optimizer=sgd
- optimizer setting `options/bic/bic_imagenet100.yaml` optimizer=sgd
- optimizer setting `options/bic/bic_imagenet1000.yaml` optimizer=sgd
- optimizer setting `options/gdumb/gdumb_cifar100.yaml` optimizer=sgd
- optimizer setting `options/gdumb/gdumb_cutmix_cifar100.yaml` optimizer=sgd
- indirect `inclearn/models/e2e.py:99` get_optimizer :: `optimizer = factory.get_optimizer(self._network.parameters(), self._opt_name, 0.1, 0.0001)`
- indirect `inclearn/models/e2e.py:111` get_optimizer :: `optimizer = factory.get_optimizer(self._network.parameters(), self._opt_name, 0.01, 0.0001)`
- indirect `inclearn/models/e2e.py:90` get_optimizer :: `optimizer = factory.get_optimizer(self._network.parameters(), self._opt_name, 0.1, 0.0001)`
- indirect `inclearn/models/fixedrepresentation.py:48` get_optimizer :: `self._optimizer = factory.get_optimizer(`

## yulu0724/SDC-IL  [adam_wd_variable]  (CVPR 2020)

- Adam `train.py:179` wd=expr:args.weight_decay :: `optimizer = torch.optim.Adam(`
- argparse `train.py:299` --weight-decay default=0.0002

## ivclab/PAE  [adam_indirect]  (ICMR 2019)

- argparse `src/train_softmax.py:1016` --weight_decay default=0.0
- script `src/add_new_task_script.sh` --weight_decay 0.0005
- script `src/add_new_task_script.sh` --weight_decay 0.0005
- script `src/add_new_task_script.sh` --weight_decay 0.0005
- script `src/experiment1_PAE.sh` --weight_decay 0.0005
- script `src/experiment1_PAE.sh` --weight_decay 0.0005
- script `src/experiment1_PAE.sh` --weight_decay 0.0005
- optimizer setting `src/add_new_task_script.sh` optimizer=ADAM
- optimizer setting `src/add_new_task_script.sh` optimizer=ADAM
- optimizer setting `src/add_new_task_script.sh` optimizer=ADAM
- optimizer setting `src/experiment1_PAE.sh` optimizer=ADAM
- optimizer setting `src/experiment1_PAE.sh` optimizer=ADAM
- optimizer setting `src/experiment1_PAE.sh` optimizer=ADAM

## kuc2477/pytorch-deep-generative-replay  [adam_wd_variable]  (NIPS 2017)

- Adam `train.py:31` wd=expr:weight_decay :: `solver_optimizer = optim.Adam(`
- Adam `train.py:35` wd=expr:weight_decay :: `generator_g_optimizer = optim.Adam(`
- Adam `train.py:39` wd=expr:weight_decay :: `generator_c_optimizer = optim.Adam(`
- argparse `main.py:44` --weight-decay default=1e-05

## RAIVNLab/supsup  [adam_wd_variable]  ( )

- Adam `main.py:233` wd=expr:args.wd :: `optimizer = optim.Adam(params, lr=lr, weight_decay=args.wd)`
- Adam `main.py:408` wd=expr:args.wd :: `optimizer = torch.optim.Adam(`
- argparse `args.py:54` --wd default=0.0001
- optimizer setting `experiments/GG/splitcifar100/configs/rn18-batche-randw.yaml` optimizer=adam
- optimizer setting `experiments/GG/splitcifar100/configs/rn18-separate-heads-randw.yaml` optimizer=adam
- optimizer setting `experiments/GG/splitcifar100/configs/rn18-separate-heads.yaml` optimizer=adam
- optimizer setting `experiments/GG/splitcifar100/configs/rn18-supsup-transfer.yaml` optimizer=adam
- optimizer setting `experiments/GG/splitcifar100/configs/rn18-supsup.yaml` optimizer=adam
- optimizer setting `experiments/GG/splitcifar100/configs/rn18-upperbound.yaml` optimizer=adam
- indirect `main.py:129` get_optimizer :: `optimizer = get_optimizer(args, model)`

## Rhyssiyan/DER-ClassIL.pytorch  [adam_wd_variable]  ( )

- Adam `inclearn/tools/factory.py:12` wd=expr:weight_decay :: `return optim.Adam(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))`
- config `codes/base/configs/1.yaml` weight_decay=0.0005
- config `codes/base/configs/1.yaml` postprocessor.weight_decay=0.0005
- config `codes/base/configs/1.yaml` decouple.weight_decay=0.0005
- config `codes/base/configs/1.yaml` pretrain.weight_decay=0.0005
- config `codes/base/configs/default.yaml` weight_decay=0.0005
- config `codes/base/configs/default.yaml` postprocessor.weight_decay=0.0005
- optimizer setting `codes/base/configs/1.yaml` optimizer=sgd
- optimizer setting `codes/base/configs/default.yaml` optimizer=sgd
- optimizer setting `exps/der_womask/cifar100/b0/10steps/configs/1.yaml` optimizer=sgd
- optimizer setting `exps/der_womask/cifar100/b0/10steps/configs/default.yaml` optimizer=sgd
- optimizer setting `exps/der_womask/cifar100/b50/10steps/configs/1.yaml` optimizer=sgd
- optimizer setting `exps/der_womask/cifar100/b50/10steps/configs/default.yaml` optimizer=sgd
- indirect `inclearn/models/align.py:112` get_optimizer :: `self._optimizer = factory.get_optimizer(filter(lambda p: p.requires_grad, self._network.parameters()),`
- indirect `inclearn/models/incmodel.py:135` get_optimizer :: `self._optimizer = factory.get_optimizer(filter(lambda p: p.requires_grad, self._network.parameters()),`

## ContinualAI/avalanche  [adam_wd_literal]  ( )

- Adam `avalanche/training/supervised/l2p.py:127` wd=absent:- :: `optimizer = torch.optim.Adam(`
- Adam `avalanche/training/supervised/l2p.py:170` wd=absent:- :: `self.optimizer = torch.optim.Adam(`
- Adam `avalanche/training/supervised/strategy_wrappers.py:489` wd=literal:0.0001 :: `optimizer_generator = Adam(`
- Adam `examples/continual_sequence_classification.py:67` wd=absent:- :: `optimizer = torch.optim.Adam(model.parameters(), lr=lr)`
- Adam `examples/dataset_inspection.py:59` wd=absent:- :: `Adam(model.parameters()),`
- Adam `examples/endless_cl_sim.py:53` wd=absent:- :: `optimizer = Adam(model.parameters(), lr=0.001)`
- Adam `examples/generative_replay_MNIST_generator.py:43` wd=absent:- :: `torch.optim.Adam(model.parameters(), lr=0.001),`
- Adam `examples/generative_replay_splitMNIST.py:59` wd=absent:- :: `torch.optim.Adam(model.parameters(), lr=0.001),`
- Adam `examples/hf_datawrapper.py:256` wd=absent:- :: `optimizer = torch.optim.Adam(model.parameters(), lr=2)`
- Adam `examples/mean_scores.py:45` wd=absent:- :: `Adam(model.parameters()),`
- argparse `examples/tvdetection/train.py:124` --wd default=0.0001
- argparse `examples/tvdetection/train.py:124` --weight-decay default=0.0001
- indirect `avalanche/training/supervised/expert_gate.py:181` make_optimizer :: `strategy.make_optimizer(**kwargs)`
- indirect `avalanche/training/templates/observation_type/batch_observation.py:83` make_optimizer :: `self.make_optimizer(reset_optimizer_state=True, **kwargs)`
- indirect `avalanche/training/templates/observation_type/batch_observation.py:87` make_optimizer :: `self.make_optimizer(reset_optimizer_state=reset_optimizer_state, **kwargs)`
- indirect `tests/test_optimizer.py:313` make_optimizer :: `strategy.make_optimizer()`

## G-U-N/PyCIL  [adam_wd_variable]  ( )

- Adam `models/il2a.py:77` wd=expr:self.args['weight_decay'] :: `optimizer = torch.optim.Adam(self._network.parameters(), lr=self.args["lr"], weight_decay=self.args["weight_decay"])`
- Adam `models/pa2s.py:78` wd=expr:self.args['weight_decay'] :: `optimizer = torch.optim.Adam(self._network.parameters(), lr=self.args["lr"], weight_decay=self.args["weight_decay"])`
- Adam `models/ssre.py:108` wd=expr:self.args['weight_decay'] :: `optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self._network.parameters(`
- Adam `utils/rl_utils/ddpg.py:123` wd=absent:- :: `self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)`
- Adam `utils/rl_utils/ddpg.py:124` wd=absent:- :: `self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)`
- config `exps/aper_finetune.json` weight_decay=0.05
- config `exps/beef.json` weight_decay=0.0005
- config `exps/fetril.json` weight_decay=0.0005
- config `exps/foster.json` weight_decay=0.0005
- config `exps/il2a.json` weight_decay=0.0002
- config `exps/memo.json` weight_decay=0.0002
- optimizer setting `exps/aper_finetune.json` optimizer=sgd
