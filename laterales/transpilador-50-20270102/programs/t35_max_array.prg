FUNCTION Main()
   LOCAL a := {4, 17, 9, 23, 6}, i, m := a[1]
   FOR i := 2 TO Len(a)
      IF a[i] > m
         m := a[i]
      ENDIF
   NEXT
   ? m
RETURN NIL
