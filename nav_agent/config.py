"""Fixed rules from the assignment brief (section 4) in one place."""

MAX_ATTEMPTS = 12          # planning attempts per request
MAX_TOOL_RETRIES = 3       # retries for one failed tool call
MAX_LLM_RETRIES = 3        # retries for one failed LLM call
LLM_RETRY_BASE_DELAY_S = 2.0   # wait 2, 4, 8 s between LLM retries...
LLM_RETRY_MAX_DELAY_S = 30.0   # ...or what the server asks (Retry-After), at most this
MAX_WAYPOINTS = 30         # waypoints per route, start and goal included
MAX_ROUTES = 3             # routes reported per request

TOLERANCE_M = 1e-6         # touching the clearance exactly is still valid
DISTINCT_M = 1.5           # distinctness distance from the brief
DISTINCT_SAFETY_M = 0.1    # we demand a little more, so we are "clearly above 1.5 m"
DISTINCT_SAMPLE_STEP_M = 0.02
TIE_M = 0.001              # primary ranking values this close are a tie

PREFERENCES = ("shortest", "clearance")
