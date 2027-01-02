FUNCTION Main()
   LOCAL a := {"uno", "dos", "tres"}, i, s := ""
   FOR i := 1 TO Len(a)
      s += a[i] + ";"
   NEXT
   ? s
RETURN NIL
