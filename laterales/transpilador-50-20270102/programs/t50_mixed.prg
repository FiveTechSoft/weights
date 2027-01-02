FUNCTION Main()
   LOCAL names := {"Ana", "Luis", "Eva"}, ages := {31, 25, 40}, i, best := 1, bestage := 31
   FOR i := 2 TO Len(ages)
      IF ages[i] > bestage
         best := i
         bestage := ages[i]
      ENDIF
   NEXT
   ? Upper(names[best]), bestage, Len(names)
RETURN NIL
