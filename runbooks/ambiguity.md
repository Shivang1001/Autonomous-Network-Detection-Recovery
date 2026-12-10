When top scorer candidates tie, flow paths cannot separate them. Discriminate with probes:

Switch vs adjacent link (blackhole vs link fault):
  1. get_route(src,dst) for a failing flow, then traceroute(src,dst).
  2. X = last node that responded; Y = next node on the intended route after X.
  3. ping(X,Y). If it FAILS, the link X-Y is faulty. If it SUCCEEDS, X forwards nothing onward: blackhole at X.

Links in series (latency faults): ping across each tied link's two endpoints and compare RTTs; the
link with the clearly higher RTT is the fault.
