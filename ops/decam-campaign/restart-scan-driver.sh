#!/bin/bash
# pidfile-based: no pattern matching at all
if [ -f /home/ubuntu/.scan-driver.pid ]; then
  kill $(cat /home/ubuntu/.scan-driver.pid) 2>/dev/null
fi
