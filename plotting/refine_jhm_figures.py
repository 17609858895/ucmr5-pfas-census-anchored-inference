"""Current three-row figures; read frozen quantitative outputs without fitting."""
from pathlib import Path
import argparse,json,os,sys,shutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
from project_paths import PROJECT_ROOT, R

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--only',nargs='*');ap.add_argument('--draft',action='store_true')
    args=ap.parse_args()
    (PROJECT_ROOT/'checks').mkdir(parents=True,exist_ok=True)
    (PROJECT_ROOT/'figure_data').mkdir(parents=True,exist_ok=True)
    for name in ['weight_calibration_sensitivity.csv','fig5c_additive_domain_shares.csv',
        'additive_domain_burden_canonical.csv','within_cell_selection_odds_curve.csv',
        'fig5c_full_inventory_shares.csv','timing_burden_sensitivity.csv','direct_budget_figure_data.csv']:
        source=R/'review_sensitivity'/name
        if source.exists():shutil.copy2(source,PROJECT_ROOT/'figure_data'/name)
    import generate_refined_figures as source
    import publication_layout as layout
    import jhm_burden_panels as burden
    import jhm_supporting_panels as supporting
    import jhm_direct_budget_panels as direct
    from f_common import C,OUTPUT
    from audit_palette_usage import validate_series_colors

    validate_series_colors('nature_new',C)
    for key in ['1','3']:
        builders,plan,size,subsizes,folder=source.TASKS[key]
        independent=[(w,round(h*.92,1)) for w,h in subsizes]
        if key=='1':independent[0]=source.ov3.FIG1_MAP_STANDALONE_MM
        canvas=source.tr4a.FIG1_FOUR_ROW_CANVAS_MM if key=='1' else (190,184)
        source.TASKS[key]=(builders,plan,canvas,independent,folder)
    builders,plan,size,subsizes,folder=source.TASKS['4']
    source.TASKS['4']=(builders,plan,(190,186),[(145,96)]*4+[(w,round(h*.92,1)) for w,h in subsizes[4:]],folder)
    source.TASKS['5']=([burden.national,burden.weight_sensitivity,burden.selection_odds,burden.composition],burden.layout5,(190,194),[(185,74),(105,83),(105,83),(185,87)],'Fig5_small_burden')
    source.TASKS['S3']=([burden.state_map,burden.state_population,burden.size_prevalence,source.rp3.projected_cost3],burden.layout_s3,(190,192),[(125,88),(110,101),(185,78),(185,83)],'FigS3_geographic_scenarios')
    source.TASKS['S1']=([source.shared_panel(supporting.interval_coverage),source.shared_panel(supporting.interval_width),source.shared_panel(supporting.fraction()),source.shared_panel(supporting.fraction(True))],supporting.layout_s1,(190,142),[(105,81)]*2+[(105,85)]*2,'FigS1_interval_completion')
    # SI Fig. S3 rows 1-2 (panels a-d); the former Fig. S6 is drawn below it as panels e-j
    source.TASKS['S3M']=(source.TASKS['S1'][0],supporting.layout_s3_merged,(190,108),[(105,81)]*2+[(105,85)]*2,'FigS3_partA')
    source.TASKS['S2']=([supporting.scenario_forest('systems'),supporting.scenario_forest('people'),source.shared_panel(source.feature_dumbbell('systems')),source.shared_panel(source.feature_dumbbell('people')),source.rp3.ablation_dots3],supporting.layout_s2,(190,182),[(115,96),(115,96),(110,78),(110,78),(180,78)],'FigS2_design_sensitivity')
    source.TASKS['7']=([source.tr4b.rules_scatter4,source.depth_eff,direct.mse,source.rp3.depth_coverage3,direct.coverage],source.tr4b.layout7_three_rows,(190,202),[(105,95),(120,95),(185,85),(115,95),(115,95)],'Fig7_next_round_design')
    (OUTPUT/'checks/figure_registry.json').write_text(json.dumps([{'number':number,'folder':values[4],'panels':len(values[0]),'canvas_mm':values[2]} for number,values in source.TASKS.items()],indent=2),encoding='utf-8')
    if args.draft:
        layout.FIG=OUTPUT/'checks/draft_figures'
        source.fs.QA=layout.FIG/'qa'
        os.environ['FIG_COMBINED_ONLY']='1';os.environ['FIG_DPI']='180'
    for number in args.only or source.TASKS:
        builders,plan,size,subsizes,folder=source.TASKS[number]
        source.save(number,builders,plan,size,subsizes,folder)


if __name__=='__main__':
    main()
