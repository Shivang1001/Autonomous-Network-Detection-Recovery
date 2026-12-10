Fault: blackhole (switch)
Symptoms: 100% loss on flows transiting the switch. Links stay up and interface counters look healthy.
Key property: a blackholed switch drops traffic passing THROUGH it, but still answers probes addressed TO it or sent FROM it.
Fix: restart_node(switch). reroute_around(switch) works only if an alternate path exists.
