"use client"

import { Badge } from "@/components/ui/badge"
import { Progress } from "@/components/ui/progress"
import { Thermometer, Clock, Zap, AlertTriangle } from "lucide-react"

interface NodeData {
  payload: {
    NodeName: string
    Temperature_Celsius: number
    Percentage_Used: number
    Power_On_Hours: number
    Critical_Warning: number
    Error_Information_Log_Entries: number
    Media_Data_Integrity_Errors: number
    device: string
    disk_type: string
    timestamp: string
  }
  result: {
    failure_probability: number
    risk_level: string
    prediction_label: string
    confidence: number
  }
}

interface CompactNodeViewProps {
  nodeKey: string
  nodeData: NodeData
}

export function CompactNodeView({ nodeKey, nodeData }: CompactNodeViewProps) {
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

  const hasWarnings =
    nodeData.payload.Critical_Warning > 0 ||
    nodeData.payload.Error_Information_Log_Entries > 0 ||
    nodeData.payload.Media_Data_Integrity_Errors > 0

  return (
    <div className="flex items-center justify-between p-4 border rounded-lg bg-card hover:bg-accent/50 transition-colors">
      <div className="flex items-center gap-4 flex-1">
        <div className="flex items-center gap-2">
          <div className="font-medium">{nodeData.payload.NodeName}</div>
          {hasWarnings && <AlertTriangle className="h-4 w-4 text-destructive" />}
        </div>

        <div className="text-sm text-muted-foreground">
          {nodeData.payload.device} • {nodeData.payload.disk_type}
        </div>

        <div className="flex items-center gap-4 text-sm">
          <div className="flex items-center gap-1">
            <Thermometer className="h-3 w-3 text-orange-500" />
            <span>{nodeData.payload.Temperature_Celsius}°C</span>
          </div>
          <div className="flex items-center gap-1">
            <Zap className="h-3 w-3 text-blue-500" />
            <span>{nodeData.payload.Percentage_Used}%</span>
          </div>
          <div className="flex items-center gap-1">
            <Clock className="h-3 w-3 text-green-500" />
            <span>{nodeData.payload.Power_On_Hours.toLocaleString()}h</span>
          </div>
        </div>
      </div>

      <div className="flex items-center gap-4">
        <div className="w-32">
          <div className="flex justify-between text-xs mb-1">
            <span>Failure Risk</span>
            <span>{(nodeData.result.failure_probability * 100).toFixed(1)}%</span>
          </div>
          <Progress value={nodeData.result.failure_probability * 100} className="h-1.5" />
        </div>

        <Badge variant={getRiskVariant(nodeData.result.risk_level)} className="min-w-16 justify-center">
          {nodeData.result.risk_level}
        </Badge>
      </div>
    </div>
  )
}
