import json,sys,os
base=sys.argv[1]
for t in sorted(os.listdir(base)):
    p=os.path.join(base,t,'random','gym_config.json')
    if not os.path.exists(p): continue
    c=json.load(open(p))
    print('=====',t,c.get('id'),'max_steps',c.get('max_episode_steps'))
    for r in c.get('rigid_object',[]):
        print('  RO',r['uid'],r['shape'].get('fpath'),'scale',r.get('body_scale'),'mass',r.get('attrs',{}).get('mass'),'vm',bool(r['shape'].get('visual_material')))
    for a in c.get('articulation',[]) or []:
        print('  ART',a['uid'],a.get('fpath'),'scale',a.get('body_scale'))
    for k,e in c['env']['events'].items():
        pr=e.get('params',{})
        ent=pr.get('entity_cfg',{}).get('uid') if isinstance(pr.get('entity_cfg'),dict) else None
        extra=''
        if e['func']=='randomize_rigid_object_pose' or 'pose' in e['func']:
            extra=f"pos={pr.get('position_range')} rot={pr.get('rotation_range')} rel={pr.get('relative_position')}"
        if 'distractor' in e['func']:
            extra=f"slots={[x['uid'] for x in pr['entity_cfgs']]} cats={pr.get('categories')} pr={pr.get('position_ranges')} avoid={pr.get('avoid_uids')} d={pr.get('min_distance_to_avoid')}"
        if 'scale' in e['func']: extra=str(pr)
        print('  EV',k,e['func'],e['mode'],e.get('interval_step',''),ent or '',extra)
