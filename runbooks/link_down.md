Fault: link_down
Symptoms: interface state is down (link_down anomaly on the link); 100% loss on every flow crossing it.
Confirm: get_link_stats(link) shows up=0.
Fix: restore_link(link). If an alternate path exists, reroute_around(link) is a temporary workaround.
