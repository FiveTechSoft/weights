FUNCTION Main()
   LOCAL a := {5, 2, 8, 1}, i, t := 0
   FOR i := 1 TO 3
      IF a[1] > a[2]
         t := a[1]
         a[1] := a[2]
         a[2] := t
      ENDIF
      IF a[2] > a[3]
         t := a[2]
         a[2] := a[3]
         a[3] := t
      ENDIF
      IF a[3] > a[4]
         t := a[3]
         a[3] := a[4]
         a[4] := t
      ENDIF
   NEXT
   ? a[1], a[2], a[3], a[4]
RETURN NIL
