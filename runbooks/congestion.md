Fault: congestion
Symptoms: utilisation above 85% on the link, elevated drops, noticeably higher RTT and some loss on flows crossing it.
Confirm: get_link_stats(link) shows high util_pct and drops_per_s.
Fix: rollback_config(link) to remove the offending policy or traffic source; reroute_around(link) as a workaround.
