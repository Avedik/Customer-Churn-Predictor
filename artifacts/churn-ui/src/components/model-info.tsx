import { useChurnModelInfo } from "@/hooks/use-churn";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui";
import { Server, Cpu, Database, Hash, Tag } from "lucide-react";
import { motion } from "framer-motion";

export function ModelInfoPanel() {
  const { data, isLoading, isError } = useChurnModelInfo();

  if (isLoading) {
    return (
      <Card className="animate-pulse">
        <CardContent className="p-8 flex justify-center items-center h-48">
          <div className="flex flex-col items-center gap-3 text-muted-foreground">
            <Cpu className="w-8 h-8 animate-bounce" />
            <span className="text-sm font-medium">Загрузка данных о модели...</span>
          </div>
        </CardContent>
      </Card>
    );
  }

  if (isError || !data) {
    return null;
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5 }}
    >
      <Card className="bg-gradient-to-br from-card to-background border-primary/10">
        <CardHeader className="border-b border-white/5 pb-4">
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-xl bg-primary/10 text-primary">
              <Server className="w-5 h-5" />
            </div>
            <CardTitle className="text-lg">Параметры модели</CardTitle>
          </div>
        </CardHeader>
        <CardContent className="pt-6">
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
            <InfoMetric
              icon={<Cpu />}
              label="Архитектура"
              value={data.model_type}
              delay={0.1}
            />
            <InfoMetric
              icon={<Database />}
              label="Всего признаков"
              value={data.features_count.toString()}
              delay={0.2}
            />
            <InfoMetric
              icon={<Hash />}
              label="Числовые признаки"
              value={data.numerical_features?.length.toString() || "0"}
              delay={0.3}
            />
            <InfoMetric
              icon={<Tag />}
              label="Категориальные признаки"
              value={data.categorical_features?.length.toString() || "0"}
              delay={0.4}
            />
          </div>

          <div className="mt-8 pt-6 border-t border-white/5">
            <div className="flex flex-col gap-4">
              <div>
                <h4 className="text-sm font-medium text-muted-foreground mb-3 flex items-center gap-2">
                  <Tag className="w-4 h-4" /> Категориальные признаки модели
                </h4>
                <div className="flex flex-wrap gap-2">
                  {data.categorical_features?.map((feat) => (
                    <span key={feat} className="px-3 py-1 rounded-full bg-secondary text-secondary-foreground text-xs font-mono">
                      {feat}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>
    </motion.div>
  );
}

function InfoMetric({ icon, label, value, delay }: { icon: React.ReactNode; label: string; value: string; delay: number }) {
  return (
    <motion.div 
      initial={{ opacity: 0, scale: 0.95 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ delay, duration: 0.4 }}
      className="flex flex-col gap-2 p-4 rounded-xl bg-white/[0.02] border border-white/[0.03]"
    >
      <div className="flex items-center gap-2 text-muted-foreground">
        <div className="[&>svg]:w-4 [&>svg]:h-4">{icon}</div>
        <span className="text-xs font-medium uppercase tracking-wider">{label}</span>
      </div>
      <span className="text-lg font-display font-semibold text-foreground truncate" title={value}>{value}</span>
    </motion.div>
  );
}
