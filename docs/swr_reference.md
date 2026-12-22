# South Western Railway map reference

This is a manually curated, partial geographic reference from the user-supplied
**South Western Railway System Map**, as on **1 April 2025**, page 1. Source file:
`1753425511781-A1 SYSTEM MAP 2025.pdf`, SHA-256
`4709d70993fab5ecdc96449d07cf8a49558d1c9ae85b7aaf8045a49620cdf122`.
The PDF itself is not included in the repository.

`data/reference/swr_stations.csv` lists selected visible stations, codes and
division groupings. It is not an exhaustive station inventory, and a route's
grouping or location on the map is not proof of a station's current division
ownership. Selection is based on junctions, divisional headquarters, prominent
map labels and selected route-table endpoints; it is not a passenger-volume rank.

`data/reference/swr_route_sections.csv` transcribes selected rows of the map's
**Group Wise Track and Electrification Details**, specifically its **route km**
column and division grouping. These are route lengths between named endpoints,
not necessarily adjacent stations, and must not be confused with running-track
kilometres or with individual chainage values printed next to map labels.
Exclusive boundaries are preserved. Map spellings are retained where practical.
The map states it is not to scale; no distance was measured from its drawing.

These are historical map references, not an authoritative live network or
operational data. Verify them against current railway sources before any use
beyond exploration. They are **not** inputs to the solver: its synthetic stations,
sections, tasks, block windows, and train movements are unchanged.
