Fault: high_latency
Symptoms: RTT jumps on every flow crossing the faulty link; no loss; interface counters look normal.
Note: links in series on the same flows (e.g. s2-s3 and h4-s3 for flows to h4) produce identical flow symptoms.
Locate it with per-hop pings across each candidate link; the faulty link shows a much higher RTT.
Fix: rollback_config(link) to remove the delay or shaping policy.
