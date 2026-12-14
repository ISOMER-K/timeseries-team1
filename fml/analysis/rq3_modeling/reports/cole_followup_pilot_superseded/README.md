# Cole pilot run — superseded

This first same-condition run is preserved as an audit trail and is **excluded from the final three-pitcher comparison**.

A target-free ID audit found that 181 previously exposed E7 Test pitches entered this pilot's development set (103 Train and 78 Validation), while 114 of the pilot's 634 Test pitches were the same pitch IDs as the old E7 Test set. The pilot Test split also had 31 games; 5 intersected the 13 old E7 Test games. Since its Test labels were opened, all 39 distinct games from the union of the old E7 Test games and pilot Test games are excluded from the corrected Cole cohort.

No E7 source predictions, locks, or recovery reports were edited. The corrected run is in `../cole_followup/` and uses a new game-hash salt on the remaining games after the exclusion list was frozen.
