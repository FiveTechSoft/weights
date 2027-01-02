FUNCTION Main()
   LOCAL s := "hola", r := "", i
   FOR i := Len(s) TO 1 STEP -1
      r += SubStr(s, i, 1)
   NEXT
   ? r
RETURN NIL
