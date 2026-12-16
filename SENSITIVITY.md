Sensitivity analysis (Section 3.4, Table 10). Put these files beside sim.py, then run in order:

  python exp_a.py                 writes train_rows.pkl
  python sensitivity.py fit       fits the predictors, writes sens_models.pkl
  python sensitivity.py run       family ranking and Method A results, writes res_sens.json
  gcc -O3 -shared -fPIC -o fastsend.so fastsend.c -lm
  python sens_control.py          Method B results, writes res_ctrl.json

Use res_ctrl.json for Method B. The "ctrl" entries inside res_sens.json come from an earlier,
smaller run (20,000 handshakes per pool, 10 seeds) and are not used in the paper.

Table 8 and Figure 6: exp_b.py and res_b.json here REPLACE the older files of the same name.
The only change is larger outcome pools (400,000 handshakes instead of 20,000).
