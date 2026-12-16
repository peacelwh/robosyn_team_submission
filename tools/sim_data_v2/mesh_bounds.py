import sys, numpy as np, trimesh
U='/workspace/RoboSynVLA/upstream/'
items=[('milk','assets/MilkBox/source/Milk_Packaging.glb',[0.0066,0.0067,0.0066]),('basket','assets/Basket/kago3_deform.obj',[1.0,0.5,0.82]),
('bottle','assets/bottle/bottle.obj',[0.15]*3),('beaker(1.4,1.4,1.5)','assets/Beaker/beaker.ply',[1.4,1.4,1.5]),('beaker(1)','assets/Beaker/beaker.ply',[1,1,1]),
('pen_holder','assets/PenHolder/pen_holder.obj',[0.56,0.45,0.56]),('the_pen','assets/Pen/the_pen.obj',[1,1.6,1.6]),
('atomic_pen','assets/Pen/atomic_pen_centered.obj',[1]*3),('fine_point_pen','assets/Pen/fine_point_pen_centered.obj',[1]*3),('a6_cuboid','assets/Pen/a6_cuboid_centered.obj',[1]*3),
('test_tube','assets/test_tube_standard.ply',[1.1,1.1,1.3]),('rack','assets/test_tube_rack_standard.ply',[1.1]*3),
('guijiao1','assets/guijiao_standard/2guijiao_standard.ply',[1.8,1.7,1.7]),('guijiao2','assets/guijiao_standard/1guijiao_standard.ply',[2.1,2,2]),
('tomato','assets/tomato/tomato_asset_simready/asset_simready.obj',[0.8]*3),('apple','assets/Apple/apple.ply',[1]*3),('apple2','assets/Apple/apple2.ply',[1]*3),
('carrot','assets/Carrot/carrot_centered.obj',[1]*3),('paper_cup(lib)','robosynchallenge/Distractor/PaperCup/paper_cup.ply',[1]*3),('cup(wp 0.75,0.75,1)','robosynchallenge/Distractor/PaperCup/paper_cup.ply',[0.75,0.75,1.0]),
('plastic_bin','robosynchallenge/Distractor/plastic_bin/obj_assets/plastic_bin.glb',[1]*3),('fork_lib','robosynchallenge/Distractor/tableware/fork/standard_fork_scale.ply',[1]*3),
('spoon_lib','robosynchallenge/Distractor/tableware/spoon/standard_spoon_a_rescale.ply',[1]*3),('beaker_mixer','assets/beaker_mixer/beaker_mixer.obj',[0.3]*3)]
for name,p,s in items:
    try:
        m=trimesh.load(U+p, force='mesh')
        lo,hi=m.bounds; ext=(hi-lo)*np.array(s); c=(lo+hi)/2*np.array(s)
        print(f"{name:22s} size_m={np.round(ext,4)} center={np.round(c,4)} zmin={np.round(lo[2]*s[2],4)}")
    except Exception as e: print(name,'ERR',e)
