FUNCTION Main()
   LOCAL g := {80, 95, 60, 75, 100}, i, s := 0, pass := 0
   FOR i := 1 TO Len(g)
      s += g[i]
      IF g[i] >= 70
         pass++
      ENDIF
   NEXT
   ? s / Len(g), pass
RETURN NIL
