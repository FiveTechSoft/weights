FUNCTION Main()
   ? IsPal("radar"), IsPal("hola"), IsPal("ana")
RETURN NIL
FUNCTION IsPal(s)
   LOCAL i, n := Len(s)
   FOR i := 1 TO Int(n / 2)
      IF SubStr(s, i, 1) != SubStr(s, n - i + 1, 1)
         RETURN .F.
      ENDIF
   NEXT
RETURN .T.
