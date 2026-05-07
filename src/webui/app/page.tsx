"use client"

import { useEffect, useState, useMemo } from "react"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Progress } from "@/components/ui/progress"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { Separator } from "@/components/ui/separator"
import { Input } from "@/components/ui/input"
import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { Label } from "@/components/ui/label"
import {
  RefreshCw,
  Server,
  HardDrive,
  Thermometer,
  Zap,
  Clock,
  AlertTriangle,
  Search,
  Grid3X3,
  List,
  Moon,
  Sun,
  LogOut,
  User,
} from "lucide-react"
import { useTheme } from "next-themes"
import { CompactNodeView } from "@/components/compact-node-view"
import { useAuth } from "@/contexts/auth-context"
import { LoginForm } from "@/components/login-form"

interface NodePayload {
  Available_Spare_Percent: number
  Available_Spare_Threshold_Percent: number
  Controller_Busy_Time_Minutes: number
  Critical_Comp_Temperature_Time_Minutes: number
  Critical_Warning: number
  Data_Units_Read_TB: number
  Data_Units_Written_TB: number
  Error_Information_Log_Entries: number
  Host_Read_Commands: number
  Host_Write_Commands: number
  Media_Data_Integrity_Errors: number
  NodeName: string
  Percentage_Used: number
  Power_Cycles: number
  Power_On_Hours: number
  Temperature_Celsius: number
  Unsafe_Shutdowns: number
  Warning_Comp_Temperature_Time_Minutes: number
  device: string
  disk_type: string
  timestamp: string
}

interface NodeResult {
  confidence: number
  failure_probability: number
  no_failure_probability: number
  prediction: number
  prediction_label: string
  risk_level: string
}

interface NodeData {
  payload: NodePayload
  result: NodeResult
}

interface ApiData {
  [key: string]: NodeData
}

export default function DiskHealthDashboard() {
  const [data, setData] = useState<ApiData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null)
  const [searchTerm, setSearchTerm] = useState("")
  const [sortBy, setSortBy] = useState("failure_probability")
  const [sortOrder, setSortOrder] = useState<"asc" | "desc">("desc")
  const [isCompactView, setIsCompactView] = useState(false)
  const { theme, setTheme } = useTheme()
  const { user, logout, loading: authLoading } = useAuth()

  const fetchData = async () => {
    try {
      setLoading(true)
      setError(null)
      const response = await fetch("https://api-sec-434ee-default-rtdb.firebaseio.com/predicition/.json")
      if (!response.ok) {
        throw new Error("Failed to fetch data")
      }
      const result = await response.json()
      setData(result)
      setLastUpdated(new Date())
    } catch (err) {
      setError(err instanceof Error ? err.message : "An error occurred")
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchData()
    const interval = setInterval(fetchData, 30000)
    return () => clearInterval(interval)
  }, [])

  const filteredAndSortedData = useMemo(() => {
    if (!data) return []

    let entries = Object.entries(data)

    // Filter by search term
    if (searchTerm) {
      entries = entries.filter(
        ([key, nodeData]) =>
          nodeData.payload.NodeName.toLowerCase().includes(searchTerm.toLowerCase()) ||
          nodeData.payload.device.toLowerCase().includes(searchTerm.toLowerCase()) ||
          nodeData.result.risk_level.toLowerCase().includes(searchTerm.toLowerCase()),
      )
    }

    // Sort data
    entries.sort(([, a], [, b]) => {
      let aValue: number
      let bValue: number

      switch (sortBy) {
        case "failure_probability":
          aValue = a.result.failure_probability
          bValue = b.result.failure_probability
          break
        case "temperature":
          aValue = a.payload.Temperature_Celsius
          bValue = b.payload.Temperature_Celsius
          break
        case "usage":
          aValue = a.payload.Percentage_Used
          bValue = b.payload.Percentage_Used
          break
        case "power_hours":
          aValue = a.payload.Power_On_Hours
          bValue = b.payload.Power_On_Hours
          break
        case "node_name":
          return sortOrder === "asc"
            ? a.payload.NodeName.localeCompare(b.payload.NodeName)
            : b.payload.NodeName.localeCompare(a.payload.NodeName)
        default:
          aValue = a.result.failure_probability
          bValue = b.result.failure_probability
      }

      return sortOrder === "asc" ? aValue - bValue : bValue - aValue
    })

    return entries
  }, [data, searchTerm, sortBy, sortOrder])

  const getRiskColor = (riskLevel: string) => {
    switch (riskLevel.toLowerCase()) {
      case "low":
        return "bg-green-500"
      case "medium":
        return "bg-yellow-500"
      case "high":
        return "bg-red-500"
      default:
        return "bg-gray-500"
    }
  }

  const getRiskVariant = (riskLevel: string) => {
    switch (riskLevel.toLowerCase()) {
      case "low":
        return "default"
      case "medium":
        return "secondary"
      case "high":
        return "destructive"
      default:
        return "outline"
    }
  }

  const formatBytes = (tb: number) => {
    return `${tb.toFixed(2)} TB`
  }

  const formatNumber = (num: number) => {
    return num.toLocaleString()
  }

  if (loading && !data) {
    return (
      <div className="min-h-screen bg-background flex items-center justify-center">
        <div className="flex items-center gap-2">
          <RefreshCw className="h-6 w-6 animate-spin" />
          <span>Loading disk health data...</span>
        </div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="min-h-screen bg-background flex items-center justify-center p-4">
        <Alert className="max-w-md">
          <AlertTriangle className="h-4 w-4" />
          <AlertDescription>
            Error loading data: {error}
            <Button onClick={fetchData} className="mt-2 w-full">
              Retry
            </Button>
          </AlertDescription>
        </Alert>
      </div>
    )
  }

  if (authLoading) {
    return (
      <div className="min-h-screen bg-background flex items-center justify-center">
        <div className="flex items-center gap-2">
          <RefreshCw className="h-6 w-6 animate-spin" />
          <span>Loading...</span>
        </div>
      </div>
    )
  }

  if (!user) {
    return <LoginForm />
  }

  return (
    <div className="min-h-screen bg-background">
      <div className="container mx-auto p-6">
        {/* Header */}
        <div className="flex items-center justify-between mb-8">
          <div>
            <h1 className="text-3xl font-bold flex items-center gap-2">
              <HardDrive className="h-8 w-8" />
              Disk Health Monitor
            </h1>
            <p className="text-muted-foreground mt-1">Real-time NVMe disk health and failure prediction</p>
          </div>
          <div className="flex items-center gap-4">
            {lastUpdated && (
              <span className="text-sm text-muted-foreground">Last updated: {lastUpdated.toLocaleTimeString()}</span>
            )}

            {user && (
              <div className="flex items-center gap-2 text-sm">
                <User className="h-4 w-4" />
                <span className="hidden sm:inline">{user.email}</span>
              </div>
            )}

            <Button variant="outline" size="icon" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>
              <Sun className="h-[1.2rem] w-[1.2rem] rotate-0 scale-100 transition-all dark:-rotate-90 dark:scale-0" />
              <Moon className="absolute h-[1.2rem] w-[1.2rem] rotate-90 scale-0 transition-all dark:rotate-0 dark:scale-100" />
              <span className="sr-only">Toggle theme</span>
            </Button>

            <Button onClick={fetchData} disabled={loading} variant="outline">
              <RefreshCw className={`h-4 w-4 mr-2 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </Button>

            {user && (
              <Button onClick={logout} variant="outline" size="icon">
                <LogOut className="h-4 w-4" />
              </Button>
            )}
          </div>
        </div>

        {/* Controls */}
        <div className="flex flex-col sm:flex-row gap-4 mb-6">
          <div className="relative flex-1">
            <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 h-4 w-4 text-muted-foreground" />
            <Input
              placeholder="Search nodes, devices, or risk levels..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="pl-10"
            />
          </div>

          <Select value={sortBy} onValueChange={setSortBy}>
            <SelectTrigger className="w-48">
              <SelectValue placeholder="Sort by" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="failure_probability">Failure Probability</SelectItem>
              <SelectItem value="temperature">Temperature</SelectItem>
              <SelectItem value="usage">Usage %</SelectItem>
              <SelectItem value="power_hours">Power Hours</SelectItem>
              <SelectItem value="node_name">Node Name</SelectItem>
            </SelectContent>
          </Select>

          <Button variant="outline" onClick={() => setSortOrder(sortOrder === "asc" ? "desc" : "asc")} className="px-3">
            {sortOrder === "asc" ? "↑" : "↓"}
          </Button>

          <div className="flex items-center space-x-2">
            <Switch id="compact-view" checked={isCompactView} onCheckedChange={setIsCompactView} />
            <Label htmlFor="compact-view" className="flex items-center gap-2">
              {isCompactView ? <List className="h-4 w-4" /> : <Grid3X3 className="h-4 w-4" />}
              Compact
            </Label>
          </div>
        </div>

        {/* Overview Cards */}
        {data && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-8">
            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Total Nodes</CardTitle>
                <Server className="h-4 w-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">{filteredAndSortedData.length}</div>
                <p className="text-xs text-muted-foreground">
                  {filteredAndSortedData.length !== Object.keys(data).length && `of ${Object.keys(data).length} total`}
                </p>
              </CardContent>
            </Card>
            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Healthy Nodes</CardTitle>
                <div className="h-2 w-2 bg-green-500 rounded-full" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {filteredAndSortedData.filter(([, node]) => node.result.risk_level.toLowerCase() === "low").length}
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Avg Temperature</CardTitle>
                <Thermometer className="h-4 w-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {filteredAndSortedData.length > 0
                    ? Math.round(
                        filteredAndSortedData.reduce((sum, [, node]) => sum + node.payload.Temperature_Celsius, 0) /
                          filteredAndSortedData.length,
                      )
                    : 0}
                  °C
                </div>
              </CardContent>
            </Card>
          </div>
        )}

        {/* Node Details */}
        {isCompactView ? (
          <div className="space-y-2">
            {filteredAndSortedData.map(([nodeKey, nodeData]) => (
              <CompactNodeView key={nodeKey} nodeKey={nodeKey} nodeData={nodeData} />
            ))}
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 xl:grid-cols-3 gap-6">
            {filteredAndSortedData.map(([nodeKey, nodeData]) => (
              <Card key={nodeKey} className="overflow-hidden">
                <CardHeader>
                  <div className="flex items-center justify-between">
                    <CardTitle className="flex items-center gap-2">
                      <Server className="h-5 w-5" />
                      {nodeData.payload.NodeName}
                    </CardTitle>
                    <Badge variant={getRiskVariant(nodeData.result.risk_level)}>
                      {nodeData.result.risk_level} Risk
                    </Badge>
                  </div>
                  <CardDescription>
                    {nodeData.payload.device} • {nodeData.payload.disk_type}
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                  {/* Failure Prediction */}
                  <div className="space-y-2">
                    <div className="flex justify-between text-sm">
                      <span>Failure Probability</span>
                      <span className="font-medium">{(nodeData.result.failure_probability * 100).toFixed(1)}%</span>
                    </div>
                    <Progress value={nodeData.result.failure_probability * 100} className="h-2" />
                    <div className="flex justify-between text-xs text-muted-foreground">
                      <span>Confidence: {(nodeData.result.confidence * 100).toFixed(1)}%</span>
                      <span>{nodeData.result.prediction_label}</span>
                    </div>
                  </div>

                  <Separator />

                  {/* Key Metrics */}
                  <div className="grid grid-cols-2 gap-4 text-sm">
                    <div className="flex items-center gap-2">
                      <Thermometer className="h-4 w-4 text-orange-500" />
                      <div>
                        <div className="font-medium">{nodeData.payload.Temperature_Celsius}°C</div>
                        <div className="text-muted-foreground">Temperature</div>
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <Zap className="h-4 w-4 text-blue-500" />
                      <div>
                        <div className="font-medium">{nodeData.payload.Percentage_Used}%</div>
                        <div className="text-muted-foreground">Used</div>
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <Clock className="h-4 w-4 text-green-500" />
                      <div>
                        <div className="font-medium">{formatNumber(nodeData.payload.Power_On_Hours)}h</div>
                        <div className="text-muted-foreground">Power On</div>
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <RefreshCw className="h-4 w-4 text-purple-500" />
                      <div>
                        <div className="font-medium">{formatNumber(nodeData.payload.Power_Cycles)}</div>
                        <div className="text-muted-foreground">Cycles</div>
                      </div>
                    </div>
                  </div>

                  <Separator />

                  {/* Data Usage */}
                  <div className="space-y-2">
                    <div className="text-sm font-medium">Data Usage</div>
                    <div className="grid grid-cols-2 gap-2 text-xs">
                      <div>
                        <div className="font-medium text-blue-600">
                          {formatBytes(nodeData.payload.Data_Units_Read_TB)}
                        </div>
                        <div className="text-muted-foreground">Read</div>
                      </div>
                      <div>
                        <div className="font-medium text-green-600">
                          {formatBytes(nodeData.payload.Data_Units_Written_TB)}
                        </div>
                        <div className="text-muted-foreground">Written</div>
                      </div>
                    </div>
                  </div>

                  {/* Warnings */}
                  {(nodeData.payload.Critical_Warning > 0 ||
                    nodeData.payload.Error_Information_Log_Entries > 0 ||
                    nodeData.payload.Media_Data_Integrity_Errors > 0) && (
                    <Alert>
                      <AlertTriangle className="h-4 w-4" />
                      <AlertDescription className="text-xs">
                        {nodeData.payload.Critical_Warning > 0 && <div>Critical warnings detected</div>}
                        {nodeData.payload.Error_Information_Log_Entries > 0 && (
                          <div>Error log entries: {nodeData.payload.Error_Information_Log_Entries}</div>
                        )}
                        {nodeData.payload.Media_Data_Integrity_Errors > 0 && (
                          <div>Data integrity errors: {nodeData.payload.Media_Data_Integrity_Errors}</div>
                        )}
                      </AlertDescription>
                    </Alert>
                  )}

                  {/* Timestamp */}
                  <div className="text-xs text-muted-foreground pt-2 border-t">
                    Last reading: {new Date(nodeData.payload.timestamp).toLocaleString()}
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        )}

        {filteredAndSortedData.length === 0 && data && (
          <div className="text-center py-12">
            <Search className="h-12 w-12 text-muted-foreground mx-auto mb-4" />
            <h3 className="text-lg font-medium mb-2">No nodes found</h3>
            <p className="text-muted-foreground">Try adjusting your search terms or filters.</p>
          </div>
        )}
      </div>
    </div>
  )
}
