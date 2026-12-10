Fault: packet_loss
Symptoms: partial (not total) loss on flows crossing the link; interface drops/s elevated on that link.
Confirm: get_link_stats(link) shows high drops_per_s with the link still up.
Fix: rollback_config(link) to remove the loss-inducing policy or fix the faulty interface.
